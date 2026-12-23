"""Output data processing: reads solver CSV results, post-processes, and writes outputs.

Nothing is imported here: ``plot_outputs`` imports ``process_outputs._timeline_breaks`` while
``process_outputs.write_outputs`` imports ``plot_outputs``, and importing one submodule must not load the whole
writer.  Import from the submodules (``flextool.process_outputs.write_outputs.write_outputs``).
"""
