# Experiment Overview

## isotropic_material_point

Tests whether the reproduced system can predict isotropic plane-strain
material-point stress histories from the paper's PWTEH benchmark. The
experiment measures both overall stress accuracy and whether the response keeps
off-plane shear components negligible for this loading condition.
The same metric definitions also score the paper's released recurrent baseline
artifacts for comparison.

## anisotropic_material_point

Tests whether the reproduced system can predict anisotropic plane-strain
material-point stress histories from the same benchmark family. The experiment
asks whether accuracy and the off-plane shear constraint remain reasonable when
the material response includes a preferred direction.
The recurrent baseline artifacts are scored on the same material-point histories
so future methods can compare both accuracy and constraint behavior.
