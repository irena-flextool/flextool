"""Output data processing: reads solver CSV results, post-processes, and writes outputs.

Nothing is imported here: ``plot_outputs`` uses ``process_outputs._output_meta`` while
``process_outputs.write_outputs`` imports ``plot_outputs``, and importing one submodule must not load the whole
writer.  Import from the submodules (``flextool.process_outputs.write_outputs.write_outputs``).
"""
