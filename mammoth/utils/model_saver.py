import copy
import os
import shutil
import torch
import torch.distributed
import torch.nn as nn
from collections import OrderedDict, deque
from glob import glob
from typing import Dict, Any, Tuple

from mammoth.distributed.components import DistributedWrapperModules
from mammoth.distributed.tasks import LocalTaskQueueManager
from mammoth.model_builder import build_model
from mammoth.models import NMTModel
from mammoth.utils.logging import logger
from mammoth.utils.misc import use_gpu
from mammoth.utils.parse import ArgumentParser

# --metric_for_best_model choices -> (validation metric name, greater_is_better)
BEST_MODEL_METRICS = {
    'mean_bleu': ('bleu', True),
    'mean_chrf': ('chrf', True),
    'mean_metricx': ('metricx', False),
    'mean_ppl': ('ppl', False),
}
DEFAULT_BEST_MODEL_METRIC = 'mean_ppl'


def build_model_saver(model_opts, opts, model, vocabs_dict, optim, task_queue_manager, frame_checkpoint_path=None):
    # _check_save_model_path
    save_model_path = os.path.abspath(opts.save_model)
    os.makedirs(os.path.dirname(save_model_path), exist_ok=True)

    model_saver = ModelSaver(
        opts.save_model,
        model,
        model_opts,
        vocabs_dict,
        optim,
        opts.keep_checkpoint,
        task_queue_manager,
        opts=opts,
        frame_checkpoint_path=frame_checkpoint_path,
    )
    return model_saver


def merge_frame_with_train_from(model_opts, vocabs_dict, current_tasks, train_from_frame):
    """Frame opts and vocab describing the whole model: the train_from model plus this run.

    With train_from, model_opts is the old frame's opts, whose `tasks` are the old run's tasks.
    Tasks and vocabs are merged (this run wins on equal keys), so converters that discover tasks
    from the frame see both the old tasks and the ones added in this run.
    """
    opts = copy.copy(model_opts)
    vocab = dict(vocabs_dict)
    if train_from_frame is not None:
        old_tasks = getattr(train_from_frame['opts'], 'tasks', None) or {}
        opts.tasks = {**old_tasks, **(current_tasks or {})}
        vocab = {**train_from_frame['vocab'], **vocab}
    elif current_tasks is not None:
        opts.tasks = current_tasks
    return opts, vocab


def carry_over_shards(train_from_prefix, new_prefix, current_names):
    """Bring the train_from shards of components this run does not have into the new checkpoint.

    A run only saves the components its model holds. Without this, extending a model with a new
    language would save the new language and the components it shares, but drop the rest of the
    model (e.g. the old source languages). Shards (and their optimizer states) are hard-linked,
    falling back to a copy across filesystems. Returns the new paths.
    """
    carried = []
    for old_path in sorted(glob(f'{train_from_prefix}_*.pt')):
        key = old_path[len(train_from_prefix) + 1:-len('.pt')]
        if key == 'frame' or key.removesuffix('_optim') in current_names:
            continue
        new_path = f'{new_prefix}_{key}.pt'
        if os.path.exists(new_path):
            continue
        try:
            os.link(old_path, new_path)
        except OSError:
            shutil.copy2(old_path, new_path)
        carried.append(new_path)
    return carried


def load_frame_checkpoint(checkpoint_path):
    """
    Load only the frame checkpoint from `checkpoint_path` if any else return `None`.

    This function is intended to be called before the fork:
    the model itself has not yet been constructed, so we don't want to load its parameters.
    We need the vocabs and data loader state from the frame.

    When a directory is passed, it tries to find checkpoints in this order:
    1. Explicit "best" naming: *_best_frame.pt
    2. Step-based naming: *_step_*_frame.pt (sorted by step number, takes latest)
    """
    checkpoint = None
    if checkpoint_path:
        if not checkpoint_path.endswith(".pt"):
            # Directory passed - try explicit "best" naming first
            best_frame = glob(os.path.join(checkpoint_path + "*_best_frame.pt"))

            if best_frame:
                # Found a best checkpoint with explicit naming
                checkpoint_path = best_frame[0]
                logger.info(f"Loading best checkpoint: {checkpoint_path}")
            else:
                # Fall back to step-based discovery
                frames = glob(os.path.join(checkpoint_path + "*_step_*_frame.pt"))
                if frames:
                    frames.sort(key=lambda s: int(s.split("step_")[-1].split("_frame")[0]))
                    checkpoint_path = frames[-1]
                    logger.info(f"Loading checkpoint by step number: {checkpoint_path}")
                else:
                    raise FileNotFoundError(
                        f"No checkpoint found at {checkpoint_path}. "
                        f"Looked for both *_best_frame.pt and *_step_*_frame.pt patterns. "
                        f"Tip: Passing a checkpoint directory path (e.g. 'models/') is strongly recommended "
                        f"and the best or latest checkpoint will be loaded automatically."
                    )

        logger.info("Loading frame checkpoint from %s" % checkpoint_path)
        checkpoint = torch.load(
            checkpoint_path,
            map_location=lambda storage, loc: storage,
            weights_only=False,
        )
    return checkpoint, checkpoint_path


def explode_model(
    model: NMTModel,
    optim,
    task_queue_manager: LocalTaskQueueManager,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Splits the model into distributed components and retrieves the state dict of each."""
    my_components = task_queue_manager.get_my_distributed_components()
    my_global_rank = task_queue_manager.global_rank
    state_dicts = OrderedDict()
    optim_state_dicts = OrderedDict()
    for component in my_components:
        name = component.get_name()
        if component.min_rank == my_global_rank:
            # Only the lowest ranked device saves a component
            state_dicts[name] = component.state_dict(model)
            # The optimizer parameters are distributed the same way as the components
            # Not all components have trainable (unfrozen) parameters, though
            if name in optim.suboptimizers:
                optim_state_dicts[name] = optim.suboptimizers[name].state_dict()
    return state_dicts, optim_state_dicts


def _migrate_wrapper_modules_from_old_checkpoint(
    checkpoint_prefix, component, model
):
    """Backward compatibility: load wrapper modules from old-format task checkpoints.

    Old checkpoints stored to_logits, post_emb_norm, pos_emb, project_emb inside
    the per-task TransformerWrapper file (e.g. decoder_task_en_is.pt).
    New checkpoints store them in a separate per-component file (e.g. decoder_wrapper_is.pt).

    This function finds any old task checkpoint that contains the relevant keys
    and loads them into the per-component module.
    """
    side_str = 'encoder' if component.side.name == 'encoder' else 'decoder'
    # Look for old-format task checkpoint files matching this component's side
    old_pattern = f"{checkpoint_prefix}_{side_str}_task_*.pt"
    old_files = glob(old_pattern)
    if not old_files:
        return False

    # The wrapper module names we're looking for in the old checkpoint
    wrapper_prefixes = ('post_emb_norm.', 'to_logits.', 'pos_emb.', 'project_emb.', 'final_logits_bias')

    for old_file in old_files:
        old_state_dict = torch.load(
            old_file,
            map_location=lambda storage, loc: storage,
            weights_only=False,
        )
        # Extract wrapper-related keys
        wrapper_state_dict = {}
        for key, value in old_state_dict.items():
            if any(key.startswith(p) or key == p for p in wrapper_prefixes):
                wrapper_state_dict[key] = value

        if wrapper_state_dict:
            logger.info(
                f"Migrating wrapper modules from old checkpoint {old_file} "
                f"into {component.get_name()} (keys: {list(wrapper_state_dict.keys())})"
            )
            component.load_state_dict(model=model, state_dict=wrapper_state_dict)
            return True

    return False


def _format_key_summary(missing_keys_summary, unexpected_keys_summary, limit=None):
    """Formats missing/unexpected checkpoint keys, showing at most `limit` of each (None = all)."""
    msg = ""
    for title, keys in (("Missing", missing_keys_summary), ("Unexpected", unexpected_keys_summary)):
        if not keys:
            continue
        msg += f"\n\n{title} parameters ({len(keys)}):"
        shown = keys if limit is None else keys[:limit]
        for key in shown:
            msg += f"\n  - {key}"
        if len(keys) > len(shown):
            msg += f"\n  ... and {len(keys) - len(shown)} more"
    return msg


def load_parameters_from_checkpoint(
    frame_checkpoint_path,
    model,
    optim,
    task_queue_manager,
    reset_optim=False,
    allow_partial_checkpoint=False,
):
    """
    Splits the model into distributed components
    and restores the state dict of each component from a checkpoint file.
    """
    if not frame_checkpoint_path:
        return
    checkpoint_prefix = frame_checkpoint_path.removesuffix("_frame.pt")

    my_components = task_queue_manager.get_my_distributed_components()
    all_ok = True
    missing_keys_summary = []
    unexpected_keys_summary = []

    for component in my_components:
        name = component.get_name()
        checkpoint_path = f"{checkpoint_prefix}_{name}.pt"
        if os.path.isfile(checkpoint_path):
            state_dict = torch.load(
                checkpoint_path,
                map_location=lambda storage, loc: storage,
                weights_only=False,
            )
            incompatible_keys = component.load_state_dict(
                model=model, state_dict=state_dict
            )
            if incompatible_keys.missing_keys or incompatible_keys.unexpected_keys:
                logger.info(f"Module {name} incompatible keys: {incompatible_keys}")
                if incompatible_keys.missing_keys:
                    missing_keys_summary.extend([f"{name}.{key}" for key in incompatible_keys.missing_keys])
                if incompatible_keys.unexpected_keys:
                    unexpected_keys_summary.extend([f"{name}.{key}" for key in incompatible_keys.unexpected_keys])
                all_ok = False
        elif isinstance(component, DistributedWrapperModules):
            # Backward compatibility: try to extract wrapper modules from old-format
            # task checkpoint files, where to_logits/post_emb_norm/etc. were stored
            # inside the per-task TransformerWrapper checkpoint.
            migrated = _migrate_wrapper_modules_from_old_checkpoint(
                checkpoint_prefix, component, model
            )
            if not migrated:
                logger.warning(
                    f"Could not find or migrate checkpoint for {name}. Affected parameters are reinitialized."
                )
                missing_keys_summary.append(f"{checkpoint_path} (entire file missing)")
                all_ok = False
        else:
            logger.warning(
                f"Could not find model checkpoint file {checkpoint_path}. Affected parameters are reinitialized."
            )
            missing_keys_summary.append(f"{checkpoint_path} (entire file missing)")
            all_ok = False

        if not reset_optim:
            optimizer_path = f"{checkpoint_prefix}_{name}_optim.pt"
            if name not in optim.suboptimizers:
                # Frozen component: it has no suboptimizer, so its saved optimizer state is not needed
                logger.info(f"Skipping optimizer state of frozen component {name}")
            elif os.path.isfile(optimizer_path):
                # The optimizer parameters are distributed the same way as the components
                optim_state_dict = torch.load(
                    optimizer_path,
                    map_location=lambda storage, loc: storage,
                    weights_only=False,
                )
                incompatible_keys = optim.suboptimizers[name].load_state_dict(
                    optim_state_dict
                )
                if incompatible_keys and (
                    incompatible_keys.missing_keys or incompatible_keys.unexpected_keys
                ):
                    logger.info(f"Optim {name} incompatible keys: {incompatible_keys}")
                    if incompatible_keys.missing_keys:
                        missing_keys_summary.extend([f"optim_{name}.{key}" for key in incompatible_keys.missing_keys])
                    if incompatible_keys.unexpected_keys:
                        unexpected_keys_summary.extend([f"optim_{name}.{key}" for key in incompatible_keys.unexpected_keys])
                    all_ok = False
            else:
                logger.warning(
                    f"Could not find optim checkpoint file {optimizer_path}. Affected parameters are reinitialized."
                )
                missing_keys_summary.append(f"{optimizer_path} (entire file missing)")
                all_ok = False
    if all_ok:
        if reset_optim:
            logger.info(f"All modules restored from checkpoint {checkpoint_prefix}")
            if optim is not None:
                logger.info("Optimizer was reset")
        else:
            logger.info(
                f"All modules and optimizer restored from checkpoint {checkpoint_prefix}"
            )
    else:
        if allow_partial_checkpoint:
            # List everything here: this is the place to check that only the intended
            # (new) components were reinitialized, not something lost to a config typo.
            logger.warning(
                "Proceeding with a partial checkpoint due to --allow_partial_checkpoint. "
                "Parameters not covered by the checkpoint keep their random initialization."
                + _format_key_summary(missing_keys_summary, unexpected_keys_summary, limit=None)
            )
        else:
            raise Exception(
                "Some parameters are missing from the checkpoint."
                + _format_key_summary(missing_keys_summary, unexpected_keys_summary, limit=10)
                + "\n\nIf this is intended (e.g. adding new components), set --allow_partial_checkpoint."
            )


def load_model_for_translation(opts, task_queue_manager, task=None, model_path=None):
    if task is None:
        raise ValueError("Must set task")
    if model_path is None:
        model_path = opts.models[0]

        # Load only the frame
    frame, frame_checkpoint_path = load_frame_checkpoint(
        checkpoint_path=opts.train_from
    )

    vocabs_dict = {
        "src": frame["vocab"].get(("src", task.src_lang)),
        "tgt": frame["vocab"].get(("tgt", task.tgt_lang)),
    }

    model_opts = ArgumentParser.checkpoint_model_opts(frame["opts"])

    model = build_model(
        model_opts,
        opts,
        vocabs_dict,
        task_queue_manager,
        single_task=task.corpus_id,
    )

    load_parameters_from_checkpoint(
        frame_checkpoint_path,
        model,
        optim=None,
        task_queue_manager=task_queue_manager,
        reset_optim=True,
        allow_partial_checkpoint=opts.allow_partial_checkpoint,
    )

    device = torch.device("cuda" if use_gpu(opts) else "cpu")
    model.to(device)
    model.eval()

    return vocabs_dict, model, model_opts
class ModelSaverBase(object):
    """Base class for model saving operations

    Inherited classes must implement private methods:
    * `_save`
    * `_rm_checkpoint
    """

    def __init__(
        self,
        base_path,
        model,
        model_opts,
        vocabs_dict,
        optim,
        keep_checkpoint=-1,
        task_queue_manager=None,
    ):
        self.base_path = base_path
        self.model = model
        self.model_opts = model_opts
        self.vocabs_dict = vocabs_dict
        self.optim = optim
        self.last_saved_step = None
        self.keep_checkpoint = keep_checkpoint
        if keep_checkpoint > 0:
            self.checkpoint_queue = deque([], maxlen=keep_checkpoint)
        assert task_queue_manager is not None
        self.task_queue_manager = task_queue_manager

    def save(self, step, data_state, moving_average=None):
        """Main entry point for model saver

        It wraps the `_save` method with checks and apply `keep_checkpoint`
        related logic
        """

        if self.keep_checkpoint == 0 or step == self.last_saved_step:
            return

        save_model = self.model
        if moving_average:
            model_params_data = []
            for avg, param in zip(moving_average, save_model.parameters()):
                model_params_data.append(param.data)
                param.data = avg.data

        chkpt_names = self._save(step, save_model, data_state, self.task_queue_manager)
        self.last_saved_step = step

        if moving_average:
            for param_data, param in zip(model_params_data, save_model.parameters()):
                param.data = param_data

        if self.keep_checkpoint > 0:
            if len(self.checkpoint_queue) == self.checkpoint_queue.maxlen:
                todel = self.checkpoint_queue.popleft()
                self._rm_checkpoint(todel)
            self.checkpoint_queue.append(chkpt_names)

    def _save(self, step, save_model, data_state, task_queue_manager):
        """Save a resumable checkpoint.

        Args:
            step (int): step number
            save_model (nn.Module): torch model to save
            data_state (dict): data streaming info
            task_queue_manager: distributed structure of modules

        Returns:
            (object, str):

            * checkpoint: the saved object
            * checkpoint_name: name (or path) of the saved checkpoint
        """

        raise NotImplementedError()

    def _rm_checkpoint(self, name):
        """Remove a checkpoint

        Args:
            name(str): name that indentifies the checkpoint
                (it may be a filepath)
        """

        raise NotImplementedError()


class ModelSaver(ModelSaverBase):
    """Simple model saver to filesystem"""

    def __init__(
        self,
        base_path,
        model,
        model_opts,
        vocabs_dict,
        optim,
        keep_checkpoint=-1,
        task_queue_manager=None,
        opts=None,
        frame_checkpoint_path=None,
    ):
        super().__init__(
            base_path,
            model,
            model_opts,
            vocabs_dict,
            optim,
            keep_checkpoint,
            task_queue_manager,
        )

        # Metric-based checkpoint tracking.
        # save_strategy/metric_for_best_model/greater_is_better are run-time
        # training config, not model architecture, so they must come from
        # `opts` (this run's live config) rather than `model_opts`. When
        # `train_from` is set, `model_opts` is loaded wholesale from the OLD
        # checkpoint's frame opts (see train_single.py::_get_model_opts), so
        # reading these off `model_opts` would silently discard the current
        # run's save_strategy in favor of whatever the source checkpoint had
        # (typically the default 'steps') -- resulting in only the metadata
        # JSON being written and no real checkpoint files being saved. Fall
        # back to `model_opts` for callers that don't pass `opts` (e.g. the
        # one-shot conversion scripts' build_model_saver() calls).
        strategy_opts = opts if opts is not None else model_opts

        # train_from checkpoint: its tasks, vocabs and the shards of components this run does not
        # have are carried into every saved checkpoint, so each one holds the whole model.
        self.current_tasks = getattr(opts, 'tasks', None) if opts is not None else None
        self.train_from_prefix = None
        self.train_from_frame = None
        if frame_checkpoint_path:
            self.train_from_prefix = frame_checkpoint_path.removesuffix('_frame.pt')
            self.train_from_frame = torch.load(frame_checkpoint_path, map_location='cpu', weights_only=False)
        self.save_strategy = getattr(strategy_opts, 'save_strategy', 'steps')
        metric = getattr(strategy_opts, 'metric_for_best_model', DEFAULT_BEST_MODEL_METRIC)
        if metric not in BEST_MODEL_METRICS:
            if opts is not None:
                raise ValueError(
                    f"metric_for_best_model={metric!r} is not supported. Choices: {sorted(BEST_MODEL_METRICS)}"
                )
            # model_opts fallback: frames saved before the option was restricted
            # may carry e.g. 'bleu'. These callers don't validate, so don't fail.
            logger.warning(
                f"Ignoring legacy metric_for_best_model={metric!r}; using {DEFAULT_BEST_MODEL_METRIC!r}"
            )
            metric = DEFAULT_BEST_MODEL_METRIC
        self.metric_for_best_model = metric
        self.greater_is_better = BEST_MODEL_METRICS[metric][1]

        # Best checkpoint tracking
        self.best_metric_value = float('-inf') if self.greater_is_better else float('inf')
        self.best_checkpoint_step = None
        self.best_checkpoint_files = None
        self.checkpoint_metadata = {}  # step -> {metric_name: value, ...}

        # Validation: warn if using metric-based strategy without proper setup
        if self.save_strategy in ['best_only', 'best_and_last', 'best_n']:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                logger.info(
                    f"Using metric-based checkpoint strategy '{self.save_strategy}'. "
                    f"Checkpoints will be saved at validation time (--valid_steps), "
                    f"not at --save_checkpoint_steps."
                )

    def _is_better_metric(self, current, best):
        """Compare metric values based on greater_is_better setting.

        This is the core comparison logic for determining if a new checkpoint
        is better than the previous best. Simple but crucial!

        Args:
            current: Current metric value (None if unavailable this round --
                e.g. the configured metric_for_best_model couldn't be computed,
                such as 'bleu' before the model produces any non-empty
                predictions)
            best: Best metric value seen so far

        Returns:
            bool: True if current is better than best
        """
        if current is None:
            return False
        if self.greater_is_better:
            return current > best
        else:
            return current < best

    def _best_metric_state(self):
        """Best-so-far tracking, stored in each checkpoint frame so a resumed run continues it."""
        if self.best_checkpoint_step is None:
            return None
        return {
            "metric": self.metric_for_best_model,
            "value": float(self.best_metric_value),
            "step": self.best_checkpoint_step,
        }

    def restore_best_metric(self, frame_checkpoint):
        """Continue best-checkpoint tracking from a `train_from` frame.

        Without this, a resumed run starts from +/-inf and its first validation
        always counts as a new best (and resets early-stopping patience).

        Returns:
            bool: True if the best value was restored.
        """
        best = frame_checkpoint.get("best_metric") if frame_checkpoint else None
        if best is None:
            logger.info("train_from frame has no best_metric (older checkpoint); best tracking starts fresh")
            return False
        if best["metric"] != self.metric_for_best_model:
            logger.info(
                f"train_from frame tracked {best['metric']}, this run uses {self.metric_for_best_model}; "
                "best tracking starts fresh"
            )
            return False
        self.best_metric_value = best["value"]
        self.best_checkpoint_step = best["step"]
        logger.info(
            f"Restored best {self.metric_for_best_model}={self.best_metric_value:.4f} "
            f"at step {self.best_checkpoint_step} from train_from frame"
        )
        return True

    def _local_scores(self, valid_stats):
        """Scores this device contributes to the cross-device mean.

        BLEU/chrF are taken per task (`bleu/<corpus_id>` keys, not the per-device
        mean under `bleu`), so a device validating several tasks weighs in once
        per task. Perplexity only exists per device: validation pools all of a
        device's tasks into one Statistics object.
        """
        if valid_stats is None:
            return []
        name, _ = BEST_MODEL_METRICS[self.metric_for_best_model]
        if name == 'ppl':
            ppl = valid_stats.ppl()
            return [] if ppl is None else [ppl]
        prefix = f'{name}/'
        return [v for k, v in valid_stats.validation_metrics.items() if k.startswith(prefix)]

    def _mean_metric_across_devices(self, valid_stats, device_context):
        """Mean of the configured metric over every validated task on every device.

        Collective: all ranks must call it, including ranks without validation
        data (they pass valid_stats=None and contribute nothing). Skipping it on
        some ranks desyncs the collective call order for the rest of the process
        group and corrupts unrelated collectives later on (e.g. the data_state
        all_gather_object in _save()).

        Returns:
            float, or None if no device produced a score this round (e.g. 'mean_bleu'
            before the model produces any non-empty predictions). `_is_better_metric`
            treats None as "not better".
        """
        scores = self._local_scores(valid_stats)
        if device_context.is_distributed():
            gathered = [None for _ in range(device_context.world_size)]
            torch.distributed.all_gather_object(gathered, scores)
            scores = [score for device_scores in gathered for score in device_scores]

        if not scores:
            logger.warning(f"No {self.metric_for_best_model} scores collected from any device!")
            return None

        mean = sum(scores) / len(scores)
        if device_context.is_master():
            logger.info(f"{self.metric_for_best_model} = {mean:.4f} (over {len(scores)} scores)")
        return mean

    def _record_metrics(self, step, valid_stats, metric_value):
        """Store this step's metrics for the metadata JSON and rotation (master only).

        The master's own task metrics are kept for reference; the key
        `metric_for_best_model` holds the cross-device mean that actually ranks
        checkpoints. Recorded even when the master has no validation data, so
        rotation still sees every step.
        """
        metrics = self._get_all_metrics(valid_stats) if valid_stats is not None else {}
        metrics[self.metric_for_best_model] = metric_value
        self.checkpoint_metadata[step] = metrics

    def _get_all_metrics(self, valid_stats):
        """Extract all available metrics from validation statistics.

        This collects all metrics into a single dictionary for metadata tracking.
        We store all metrics (not just the one we're optimizing for) so users
        can see the full picture when reviewing checkpoint history.

        Args:
            valid_stats: Statistics object with validation metrics

        Returns:
            dict: Dictionary of metric_name -> value
        """
        ppl_value = valid_stats.ppl()
        metrics = {
            'perplexity': ppl_value,
            'ppl': ppl_value,  # Alias for backward compatibility
            'loss': valid_stats.loss,
            'cross_entropy': valid_stats.xent()
        }
        # Add accuracy if available (n_correct must be tracked)
        if hasattr(valid_stats, 'n_correct') and valid_stats.n_correct is not None:
            metrics['accuracy'] = valid_stats.accuracy()
        # Add any custom validation metrics
        if hasattr(valid_stats, 'validation_metrics'):
            metrics.update(valid_stats.validation_metrics)
        return metrics

    def _rm_checkpoint_by_step(self, step):
        """Remove all checkpoint files associated with a given step.

        When rotating checkpoints, we need to clean up all the files for a
        given training step. In MAMMOTH's distributed setup, each step produces
        multiple files (one per component + optimizers), so we use glob pattern
        matching to find and delete them all.

        Args:
            step: Training step number whose checkpoints should be deleted
        """
        # Find checkpoint files matching this step
        checkpoint_pattern = f"*_step_{step}_*.pt"
        checkpoint_dir = os.path.dirname(self.base_path)

        files_to_delete = glob(os.path.join(checkpoint_dir, checkpoint_pattern))

        for file_path in files_to_delete:
            try:
                os.remove(file_path)
                logger.debug(f"Deleted checkpoint file: {file_path}")
            except OSError as e:
                logger.warning(f"Failed to delete {file_path}: {e}")

    def _write_checkpoint_metadata(self):
        """Write checkpoint metadata to JSON file.

        This creates a human-readable summary of all checkpoints and which one
        is best. Super useful for inspecting training runs and finding the best
        checkpoint to use for inference or fine-tuning.

        The JSON file includes:
        - Best checkpoint info (step, metric value, all metrics at that step)
        - All checkpoint history with their metrics
        - Configuration settings used
        """
        import json

        metadata_file = f"{self.base_path}_checkpoint_metadata.json"

        # This can be the first checkpoint-related write of the run (e.g. the
        # save_strategy='steps' path calls this from track_metric() before any
        # actual _save()), so the directory isn't guaranteed to exist yet.
        metadata_dir = os.path.dirname(metadata_file)
        if metadata_dir:
            os.makedirs(metadata_dir, exist_ok=True)

        metadata = {
            "best_checkpoint": {
                "step": self.best_checkpoint_step,
                "metric_name": self.metric_for_best_model,
                "metric_value": float(self.best_metric_value) if self.best_checkpoint_step else None,
                "all_metrics": self.checkpoint_metadata.get(self.best_checkpoint_step, {}) if self.best_checkpoint_step else {},
                "uses_explicit_naming": self.save_strategy != 'steps'
            },
            "all_checkpoints": {
                str(step): {k: float(v) if isinstance(v, (int, float)) else v
                           for k, v in metrics.items()}
                for step, metrics in self.checkpoint_metadata.items()
            },
            "config": {
                "save_strategy": self.save_strategy,
                "keep_checkpoint": self.keep_checkpoint,
                "metric_for_best_model": self.metric_for_best_model,
                "greater_is_better": self.greater_is_better
            }
        }

        try:
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
            logger.debug(f"Wrote checkpoint metadata to {metadata_file}")
        except Exception as e:
            logger.warning(f"Failed to write checkpoint metadata: {e}")

    def _rotate_checkpoints_by_metric(self):
        """Rotate checkpoints based on the configured save_strategy.

        This is where the magic happens for metric-based checkpoint management!
        Different strategies for what to keep:

        - best_only: Keep only the single best checkpoint
        - best_and_last: Keep the best + N most recent (N = keep_checkpoint)
        - best_n: Keep top N checkpoints by metric value (N = keep_checkpoint)

        The rotation only happens if keep_checkpoint > 0. If keep_checkpoint is -1,
        we keep all checkpoints (no rotation).
        """
        if self.keep_checkpoint <= 0:
            return  # No rotation needed (keep all checkpoints)

        all_steps = sorted(self.checkpoint_metadata.keys())

        if self.save_strategy == 'best_only':
            # Keep only the best checkpoint
            steps_to_keep = {self.best_checkpoint_step} if self.best_checkpoint_step else set()

        elif self.save_strategy == 'best_and_last':
            # Keep best + N most recent
            steps_to_keep = {self.best_checkpoint_step} if self.best_checkpoint_step else set()
            recent_steps = all_steps[-self.keep_checkpoint:]
            steps_to_keep.update(recent_steps)

        elif self.save_strategy == 'best_n':
            # Keep top N by metric value
            worst = float('-inf') if self.greater_is_better else float('inf')

            def rank_key(step):
                value = self.checkpoint_metadata[step].get(self.metric_for_best_model)
                return worst if value is None else value

            sorted_by_metric = sorted(all_steps, key=rank_key, reverse=self.greater_is_better)
            steps_to_keep = set(sorted_by_metric[:self.keep_checkpoint])

        else:
            return  # Unknown strategy, don't delete anything

        # Delete checkpoints not in steps_to_keep
        for step in all_steps:
            if step not in steps_to_keep:
                metric_value = self.checkpoint_metadata[step].get(self.metric_for_best_model, 'N/A')
                logger.info(
                    f"Deleting checkpoint at step {step} "
                    f"({self.metric_for_best_model}={metric_value})"
                )
                self._rm_checkpoint_by_step(step)
                del self.checkpoint_metadata[step]

    def track_metric(self, step, valid_stats, device_context):
        """Track validation metrics without saving a checkpoint.

        Performs collective ops (metric aggregation across devices) and updates
        best-metric tracking, but does NOT write checkpoint files to disk.
        Use this after validation when save_strategy='steps', so that metric
        tracking stays up-to-date while actual saving is controlled solely by
        save_checkpoint_steps.

        All ranks must call this method together because it contains
        all_gather_object for metric aggregation.

        Args:
            step: Current training step
            valid_stats: Statistics object with validation metrics (None if no validation on this device)
            device_context: Distributed training device context

        Returns:
            bool: True if this is a new best metric
        """
        # Collective: every rank must reach this call.
        metric_value = self._mean_metric_across_devices(valid_stats, device_context)

        if device_context.is_master():
            self._record_metrics(step, valid_stats, metric_value)

        # Update best checkpoint tracking (no file ops, just bookkeeping)
        is_new_best = self._is_better_metric(metric_value, self.best_metric_value)
        if is_new_best:
            self.best_metric_value = metric_value
            self.best_checkpoint_step = step
            logger.info(
                f"New best metric at step {step} with "
                f"{self.metric_for_best_model}={metric_value:.4f}"
            )

        # Write metadata file so users can inspect metric history
        if device_context.is_master():
            self._write_checkpoint_metadata()

        return is_new_best

    def save_with_metric(self, step, data_state, valid_stats, device_context, moving_average=None):
        """Save checkpoint with validation metric tracking.

        This is the entry point for metric-based checkpoint strategies
        (best_only, best_and_last, best_n). It:
        1. Tracks metrics via track_metric() (includes collective ops)
        2. Saves the checkpoint (via _save)
        3. Applies explicit naming for best checkpoints
        4. Rotates old checkpoints based on the strategy

        For save_strategy='steps', use track_metric() instead — actual saving
        is handled by the step-based save logic in the trainer.

        Args:
            step: Current training step
            data_state: Data iterator state
            valid_stats: Statistics object with validation metrics (None if no validation on this device)
            device_context: Distributed training device context
            moving_average: Optional moving average model state

        Returns:
            bool: True if this is a new best checkpoint
        """
        if self.keep_checkpoint == 0 or step == self.last_saved_step:
            return False

        # Collective: every rank must reach this call regardless of local state.
        metric_value = self._mean_metric_across_devices(valid_stats, device_context)

        if device_context.is_master():
            self._record_metrics(step, valid_stats, metric_value)

        # Determine if this is a new best checkpoint. Update the tracking before
        # _save() so this step's frame already records itself as the best.
        is_new_best = self._is_better_metric(metric_value, self.best_metric_value)
        old_best_step = self.best_checkpoint_step
        if is_new_best:
            self.best_metric_value = metric_value
            self.best_checkpoint_step = step

        # Handle moving average temporarily if provided
        save_model = self.model
        model_params_data = []
        if moving_average:
            for avg, param in zip(moving_average, save_model.parameters()):
                model_params_data.append(param.data)
                param.data = avg.data

        # Perform the actual checkpoint save
        checkpoint_files = self._save(step, save_model, data_state, self.task_queue_manager)
        self.last_saved_step = step

        # Restore original parameters if moving average was used
        if moving_average:
            for param_data, param in zip(model_params_data, save_model.parameters()):
                param.data = param_data

        # CRITICAL: Synchronize all devices after saving checkpoint files
        # This ensures all devices have finished writing their components to disk
        # before we attempt to rename files (which requires all files to exist)
        if device_context.is_distributed():
            torch.distributed.barrier()

        # Update best checkpoint tracking
        if is_new_best:
            self.best_checkpoint_files = checkpoint_files

            logger.info(
                f"New best checkpoint at step {step} with "
                f"{self.metric_for_best_model}={metric_value:.4f}"
            )
            if old_best_step is not None:
                logger.info(f"Previous best was step {old_best_step}")

            # Apply explicit naming when save_strategy is metric-based
            # Only the master device should rename files to avoid race conditions
            if device_context.is_master():
                # Revert old best checkpoint to step-based naming (if exists)
                if old_best_step is not None:
                    self._revert_best_checkpoint_naming(old_best_step)

                # Apply explicit naming to new best checkpoint
                self._apply_best_checkpoint_naming(step, checkpoint_files)

        # Handle checkpoint rotation based on strategy
        # Only the master device should manage checkpoint files (rotation and metadata)
        if device_context.is_master():
            self._rotate_checkpoints_by_metric()

            # Write checkpoint metadata file
            self._write_checkpoint_metadata()

        return is_new_best

    def _apply_best_checkpoint_naming(self, step, checkpoint_files):
        """Rename checkpoint files from step-based to explicit best naming.

        Renames files matching pattern:
            {base_path}_step_{step}_{component}.pt -> {base_path}_best_{component}.pt
            {base_path}_step_{step}_{component}_optim.pt -> {base_path}_best_{component}_optim.pt

        This makes the best checkpoint easy to identify and load with train_from.

        IMPORTANT: In distributed training, each device only saves its own components,
        but we need to rename ALL components for this step (across all devices).
        Therefore, we use glob to find all files for this step, not just checkpoint_files.

        Args:
            step: Step number of the best checkpoint
            checkpoint_files: List of checkpoint file paths that were just saved by THIS device
        """
        renamed_files = []

        # Find ALL checkpoint files for this step (across all devices)
        # Pattern: {base_path}_step_{step}_*.pt
        checkpoint_dir = os.path.dirname(self.base_path) or '.'
        base_name = os.path.basename(self.base_path)
        step_pattern = f"{base_name}_step_{step}_*.pt"

        all_step_files = glob(os.path.join(checkpoint_dir, step_pattern))

        if not all_step_files:
            logger.warning(f"No checkpoint files found for step {step} with pattern {step_pattern}")
            return

        logger.info(f"Renaming {len(all_step_files)} checkpoint files to 'best' naming for step {step}")

        for old_path in all_step_files:
            filename = os.path.basename(old_path)
            # Remove the .pt extension
            name_without_ext = filename.rsplit('.pt', 1)[0]
            # Split by _step_{step}_
            parts = name_without_ext.split(f'_step_{step}_', 1)

            if len(parts) == 2:
                # Get the directory path
                dir_path = os.path.dirname(old_path)
                base_prefix = parts[0]  # e.g., model (without path)
                component_suffix = parts[1]  # e.g., encoder or encoder_optim

                # Construct new path with "best" naming
                new_filename = f"{base_prefix}_best_{component_suffix}.pt"
                if dir_path:
                    new_path = os.path.join(dir_path, new_filename)
                else:
                    new_path = new_filename

                try:
                    # Rename the file
                    os.rename(old_path, new_path)
                    renamed_files.append(new_path)
                    logger.debug(f"Renamed best checkpoint: {old_path} -> {new_path}")
                except OSError as e:
                    logger.warning(f"Failed to rename {old_path} to {new_path}: {e}")
                    renamed_files.append(old_path)  # Keep old path if rename fails
            else:
                logger.warning(f"Could not parse checkpoint path for renaming: {old_path}")
                renamed_files.append(old_path)

        # Update the tracked best checkpoint files with new paths
        self.best_checkpoint_files = renamed_files

        logger.info(f"Successfully renamed {len(renamed_files)} files to 'best' naming")

    def _revert_best_checkpoint_naming(self, step):
        """Revert checkpoint files from explicit best naming back to step-based naming.

        This is called when a new best checkpoint is found, and we need to handle
        the old best checkpoint. The old best checkpoint is reverted to step-based
        naming so it can be managed by the normal rotation logic.

        Renames files matching pattern:
            {base_path}_best_{component}.pt -> {base_path}_step_{step}_{component}.pt
            {base_path}_best_{component}_optim.pt -> {base_path}_step_{step}_{component}_optim.pt

        Args:
            step: Step number to revert to (the old best checkpoint's step)
        """
        # Find all files with "best" naming in the checkpoint directory
        checkpoint_dir = os.path.dirname(self.base_path) or '.'
        base_name = os.path.basename(self.base_path)
        checkpoint_pattern = f"{base_name}_best_*.pt"

        best_files = glob(os.path.join(checkpoint_dir, checkpoint_pattern))

        for old_path in best_files:
            filename = os.path.basename(old_path)
            # Remove the .pt extension
            name_without_ext = filename.rsplit('.pt', 1)[0]
            # Split by _best_
            parts = name_without_ext.split('_best_', 1)

            if len(parts) == 2:
                dir_path = os.path.dirname(old_path)
                base_prefix = parts[0]  # e.g., model
                component_suffix = parts[1]  # e.g., encoder or encoder_optim

                # Construct new path with step-based naming
                new_filename = f"{base_prefix}_step_{step}_{component_suffix}.pt"
                if dir_path:
                    new_path = os.path.join(dir_path, new_filename)
                else:
                    new_path = new_filename

                try:
                    # Rename the file
                    os.rename(old_path, new_path)
                    logger.debug(f"Reverted best checkpoint naming: {old_path} -> {new_path}")
                except OSError as e:
                    logger.warning(f"Failed to rename {old_path} to {new_path}: {e}")

    def _save(self, step, model, data_state, task_queue_manager):
        model = model.module if isinstance(model, nn.DataParallel) else model
        device_context = task_queue_manager.device_context

        tmp_checkpoint_paths = []

        module_state_dicts, optim_state_dicts = explode_model(
            model, self.optim, task_queue_manager
        )

        # The master device stores the frame
        if device_context.is_master():
            frame_opts, frame_vocab = merge_frame_with_train_from(
                self.model_opts, self.vocabs_dict, self.current_tasks, self.train_from_frame
            )
            module_state_dicts["frame"] = {
                "vocab": frame_vocab,
                "opts": frame_opts,
                "global_training_step": self.optim.global_training_step,
            }
            best_metric = self._best_metric_state()
            if best_metric is not None:
                module_state_dicts["frame"]["best_metric"] = best_metric

        # In a distributed context, aggregate all data states for corpus restoration
        if device_context.is_distributed():
            data_states = [None for _ in range(device_context.world_size)]
            torch.distributed.all_gather_object(data_states, data_state)
            data_state = {k: v for state in data_states for k, v in state.items()}
        if device_context.is_master():
            module_state_dicts["frame"]["data_state"] = data_state

        # Ensure the directory for checkpoint files exists
        checkpoint_dir = os.path.dirname(self.base_path)
        os.makedirs(checkpoint_dir, exist_ok=True)

        for key, state_dict in module_state_dicts.items():
            # The exploded state_dicts across different devices only contain one copy of each module:
            # on the lowest ranked device having that module.
            # There is no race condition.
            checkpoint_path = f"{self.base_path}_step_{step}_{key}.pt"
            optimizer_path = f"{self.base_path}_step_{step}_{key}_optim.pt"
            if os.path.isfile(checkpoint_path):
                logger.debug(
                    "{} - not saving {} as it is already present".format(
                        device_context.id, checkpoint_path
                    )
                )
            else:
                if key != "frame" and key in optim_state_dicts:
                    logger.info(
                        f"Saving module checkpoint {checkpoint_path} and optimizer {optimizer_path}"
                    )
                    torch.save(optim_state_dicts[key], optimizer_path)
                    tmp_checkpoint_paths.append(optimizer_path)
                else:
                    logger.info(
                        f"Saving module checkpoint {checkpoint_path} (no optimizer to save)"
                    )
                torch.save(state_dict, checkpoint_path)
                tmp_checkpoint_paths.append(checkpoint_path)

        if device_context.is_master() and self.train_from_prefix:
            current_names = {c.get_name() for c in task_queue_manager.distributed_components}
            carried = carry_over_shards(self.train_from_prefix, f"{self.base_path}_step_{step}", current_names)
            if carried:
                logger.info(
                    f"Carried {len(carried)} files of components not in this run over from "
                    f"{self.train_from_prefix}: {[os.path.basename(p) for p in carried]}"
                )
            tmp_checkpoint_paths.extend(carried)

        return tmp_checkpoint_paths

    def _rm_checkpoint(self, names):
        for name in names:
            if os.path.exists(name):
                try:
                    os.remove(name)
                except BaseException:
                    logger.warning(f"Failed to delete {name}")
