# Copyright (C) 2022 - 2026 Synopsys, Inc. and ANSYS, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

""".. _ref_example_TBROM_geometrical_rom:

3D field ROM example with a geometry ROM
----------------------------------------

This example shows how to use PyTwin to evaluate a twin containing a physical
field ROM and an associated geometry ROM. The geometry ROM predicts the point
coordinates on which the physical field is displayed. Changing a geometrical
input updates both the field results and their point-cloud geometry.
"""

# sphinx_gallery_thumbnail_path = '_static/TBROM_geo_rom_init2.png'

###############################################################################
# The twin used here contains a geometry ROM named ``geoRom1`` and a physical
# ROM named ``physicalROM1_geoRom1``. The scalar input ``inlet_radius_offset``
# controls a change in geometry. The example first displays the results with
# the default inputs, then reinitializes the twin with a different inlet radius
# offset and displays the updated point cloud.

###############################################################################
# Configure the twin in Twin Builder
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Before exporting the TWIN file, prepare the ROMs and their connections:
#
# * Export the geometry ROM as a coordinate field, identified by
#   ``pointsCoordinates`` in its settings.json file. Its output must contain three
#   absolute XYZ coordinates for an associated physical ROM, with matching sample
#   count, ordering, and length units.
# * Use the geometry ROM instance name as a suffix of the associated physical
#   ROM instance name. Here, ``physicalROM1_geoRom1`` is associated with
#   ``geoRom1``.
# * Enable the output mode coefficients for both ROMs and connect all of them
#   to twin outputs. Because this twin contains multiple TBROMs, use the
#   coefficient naming convention with the ROM instance name suffix.
# * Expose ``inlet_radius_offset`` as a twin input and connect it to the
#   appropriate ROM inputs in the assembled model.
#
# .. image:: /_static/TBROM_geo_rom_composition.png
#   :width: 207pt
#   :align: center

###############################################################################
# .. note::
#   The point coordinates of the physical ROM are provided by the associated geometry ROM,
#   so no ``points.bin`` file is required for the point cloud returned by
#   :func:`TwinModel.get_tbrom_output_field() <pytwin.TwinModel.get_tbrom_output_field>`,
#   for :func:`TwinModel.generate_points() <pytwin.TwinModel.generate_points>`, or for
#   :func:`TwinModel.project_tbrom_on_mesh() <pytwin.TwinModel.project_tbrom_on_mesh>`
#   without interpolation. For interpolated projection, embed the geometry ROM's
#   ``points.bin`` when exporting it. These points must represent the reference geometry
#   of the target mesh, with the same ordering and units as the ROM output points.
#   The projected mesh is updated with the geometry at each evaluation.
#
#   The geometry ROM itself is not meant to be used directly: these methods, applied to it,
#   still require its geometry to be embedded.

###############################################################################
# Perform required imports
# ~~~~~~~~~~~~~~~~~~~~~~~~
# Import PyTwin for evaluation and PyVista for point-cloud visualization.
# This example requires the ``pytwin[graphics]`` dependencies.

from pytwin import TwinModel, download_file
import pyvista as pv

###############################################################################
# Select the twin file and physical ROM
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Place the exported ``TwinGeomRom.twin`` file in the working directory, or
# replace ``twin_file`` with its local filepath.

twin_file = download_file("TwinGeomRom.twin", "twin_files", force_download=True)

###############################################################################
# Evaluate and visualize the default geometry
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Load the twin and retrieve the physical ROM's point-cloud dataset.
# Initializing evaluation reconstructs both ROM outputs and updates the
# physical ROM's point coordinates using the associated geometry ROM.

twin_model = TwinModel(twin_file)
print(twin_model.tbrom_names_physical)
romname = twin_model.tbrom_names_physical[0]
rom_results = twin_model.get_tbrom_output_field(romname)
twin_model.initialize_evaluation()

plotter = pv.Plotter()
plotter.set_background("white")
plotter.add_axes()
plotter.add_mesh(rom_results, scalar_bar_args={"color": "black"})
plotter.view_isometric(negative=True)
plotter.show()

###############################################################################
# .. image:: /_static/TBROM_geo_rom_init1.png
#   :width: 207pt
#   :align: center

###############################################################################
# Evaluate and visualize the modified geometry
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Reinitialize the twin with a different inlet radius offset. The
# field results and geometry are updated automatically, so the same reference can
# be used to display the new geometry and field values without retrieving it
# again. These updates affect the point cloud, not a separate CFD/FEA mesh.

rom_inputs = {"inlet_radius_offset": 0.0035}
twin_model.initialize_evaluation(inputs=rom_inputs)

plotter = pv.Plotter()
plotter.set_background("white")
plotter.add_axes()
plotter.add_mesh(rom_results, scalar_bar_args={"color": "black"})
plotter.view_isometric(negative=True)
plotter.show()

###############################################################################
# .. image:: /_static/TBROM_geo_rom_init2.png
#   :width: 207pt
#   :align: center
