.. _ref_contributing:

==========
Contribute
==========

Overall guidance on contributing to a PyAnsys library appears in the
`Contributing <https://dev.docs.pyansys.com/how-to/contributing.html>`_ topic
in the *PyAnsys Developer's Guide*. Ensure that you are thoroughly familiar with
this guide before attempting to contribute to PyTwin.
 
The following contribution information is specific to PyTwin.

Post issues
-----------
Use the `PyTwin Issues <https://github.com/ansys/pytwin/issues>`_ page to
submit questions, report bugs, and request new features.

Clone the repository
--------------------
Install `uv <https://docs.astral.sh/uv/getting-started/installation/>`_ and Python
3.12, 3.13, or 3.14. Clone the repository and install PyTwin in editable mode
with the locked test dependencies:

.. code::

    git clone https://github.com/ansys/pytwin.git
    cd pytwin
    uv sync --locked --group tests --group quality --extra graphics

Run ``uv lock`` after changing dependencies and commit the updated ``uv.lock``.


Build documentation
-------------------
To build the PyTwin documentation locally, in the root directory of the
repository, run this code:

.. code:: 

    uv sync --locked --group doc --extra graphics
    cd doc
    make html


After the build completes, the HTML documentation is located in the
``doc/_build/html`` directory. You can load the ``index.html`` file in
this directory into a web browser.

You can clear the documentation build directory with ``make clean`` from
the ``doc`` directory (or ``make.bat clean`` on Windows):

.. code::

    cd doc
    make clean


Run unitary tests
-----------------
To run the tests from the root directory using the locked dependencies:

.. code::

    uv run --locked --group tests --extra graphics pytest --cov=pytwin --cov-report=term --cov-report=xml:.cov/coverage.xml --cov-report=html:.cov/html tests -vv


Adhere to code style
--------------------
PyTwin is compliant with the `PyAnsys code style
<https://dev.docs.pyansys.com/coding-style/index.html>`_. It uses the tool
`pre-commit <https://pre-commit.com/>`_ to check the code style. Install the
quality dependencies and activate the Git hooks with this command:

.. code:: bash

    uv run --locked --group quality pre-commit install

To run all checks manually, use:

.. code:: bash

    uv run --locked --group quality pre-commit run --all-files --show-diff-on-failure

