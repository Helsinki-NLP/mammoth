Serve
=====

Run a local Mammoth translation server with an HTTP API and a web page, or translate a
file and exit. See :doc:`../serving` for the guide and the API.

.. code-block:: bash

    mammoth_serve --model path/to/checkpoint_dir                  # training checkpoint
    mammoth_serve --model ./model                                 # folder made by mammoth_download
    mammoth_serve --model org/mammoth-modular --tasks eng-spa,deu-fra
    mammoth_serve --model path/to/checkpoint_dir --tasks eng-spa --src-file in.txt.gz --output out.txt

``--model`` takes a training checkpoint directory or any Hugging Face export (modular,
``--single-artifact`` bundle or standalone; a local directory or a Hub repo id). By default
only the directions whose files are already on disk are loaded, so nothing is downloaded at
start. Other directions can be loaded, and downloaded if needed, later from the web page or
with ``POST /api/tasks``.

With ``--src-file`` the server does not start: the file is translated with the one direction in
``--tasks`` and the command exits. The input has one segment per line, and the output has
exactly one line per input line, in the same order (empty lines stay empty).

.. argparse::
    :filename: ../../mammoth/bin/serve.py
    :func: get_parser
    :prog: mammoth_serve
    :nodescription:
