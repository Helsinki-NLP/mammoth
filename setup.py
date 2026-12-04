#!/usr/bin/env python
from setuptools import setup, find_packages
from os import path

this_directory = path.abspath(path.dirname(__file__))
with open(path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='mammoth-nlp',
    description='Massively Multilingual Modular Open Translation @ Helsinki',
    long_description=long_description,
    long_description_content_type='text/markdown',
    version='0.3.0',
    packages=find_packages(),
    package_data={"mammoth.serving": ["static/*"]},  # mammoth_serve web page
    project_urls={
        "Documentation": "https://helsinki-nlp.github.io/mammoth/",
        # "Forum": "http://forum.opennmt.net/",
        # "Gitter": "https://gitter.im/OpenNMT/OpenNMT-py",
        "Source": "https://github.com/Helsinki-NLP/mammoth",
    },
    python_requires=">=3.11",
    # Keep in sync with requirements.txt (see the comments there for why each bound exists).
    install_requires=[
        "torch>=2.8",
        "numpy>=2.0",
        "einops>=0.8.1",
        "transformers>=5.24,<6",
        "tokenizers>=0.23.1",
        "huggingface-hub>=1.31",
        "safetensors>=0.6.2",
        "PyYAML>=6.0.2",
        "ConfigArgParse>=1.7.1",
        "click>=8.0",
        "tqdm>=4.67.1",
        "tensorboard>=2.20.0",
        "sacrebleu>=2.5.1",
        # Local translation server (mammoth/serving): mammoth_serve.
        "fastapi>=0.115",
        "uvicorn>=0.30",
    ],
    extras_require={
        # Deprecated: use HF tokenizers. 0.2.2 changes tokenization and breaks test_sentencepiece.
        "sentencepiece": ["sentencepiece==0.2.1"],
        # CPU affinity binding on LUMI (train_single.py skips it if missing).
        "affinity": ["psutil"],
        # Empty since 0.3.1: the server is part of the base install. Kept so that
        # `pip install 'mammoth-nlp[server]'` (0.3.0 docs, model cards on the Hub) still works.
        "server": [],
    },
    entry_points={
        "console_scripts": [
            "mammoth_train=mammoth.bin.train:main",
            "mammoth_translate=mammoth.bin.translate:main",
            # "mammoth_config_config=mammoth.bin.config_config:main",
            # Depends on the config_config template format; planned for deprecation with it.
            # "mammoth_generate_synth_data=mammoth.bin.generate_synth_data:main",
            # "onmt_release_model=mammoth.bin.release_model:main",
            # "onmt_average_models=mammoth.bin.average_models:main",
            "mammoth_build_vocab=mammoth.bin.build_vocab:main",
            "mammoth_export_hf=mammoth.hf_integration.to_hf.convert_mammoth_to_hf:main",
            "mammoth_upload=mammoth.hf_integration.to_hf.push_to_hub:main",
            "mammoth_download=mammoth.hf_integration.to_hf.model_downloader:main",
            "mammoth_serve=mammoth.bin.serve:main",
        ],
    },
)
