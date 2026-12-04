Hugging Face integration
========================

Export a Mammoth checkpoint to Hugging Face format and load the result
(see :doc:`exporting_to_huggingface`), or import a pretrained Hugging Face
model into Mammoth (see :doc:`importing_from_huggingface`).

Import
------

.. autofunction:: mammoth.hf_integration.from_hf.import_hf.convert_hf_to_mammoth

.. autodata:: mammoth.hf_integration.from_hf.import_hf.SUPPORTED_MODEL_TYPES
    :no-value:

Export
------

.. autofunction:: mammoth.hf_integration.to_hf.convert_mammoth_to_hf.convert_checkpoint

.. autofunction:: mammoth.hf_integration.to_hf.convert_mammoth_to_hf.convert_multi_task_artifact

.. autofunction:: mammoth.hf_integration.to_hf.convert_mammoth_to_hf.convert_modular


Model
-----

.. autoclass:: mammoth.hf_integration.to_hf.configuration_mammoth.MammothConfig

.. autoclass:: mammoth.hf_integration.to_hf.modeling_mammoth.MammothForConditionalGeneration
    :members: forward, get_encoder

.. autoclass:: mammoth.hf_integration.to_hf.mammoth_hub.MammothHub
    :members:


Loading and translating
-----------------------

.. autofunction:: mammoth.hf_integration.to_hf.inference.load_model

.. autofunction:: mammoth.hf_integration.to_hf.inference.translate


Hub
---

.. autofunction:: mammoth.hf_integration.to_hf.push_to_hub.push

.. autofunction:: mammoth.hf_integration.to_hf.model_downloader.download
