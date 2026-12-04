Download
========

Download a Mammoth model from the Hugging Face Hub for offline use. For bundles and modular
repos, ``--task`` (or ``--src`` / ``--tgt``) downloads only the files that direction needs.

.. argparse::
    :module: mammoth.hf_integration.to_hf.model_downloader
    :func: get_parser
    :prog: mammoth_download
    :nodescription:
