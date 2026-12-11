"""Synthetic undistorted b0 from a T1 (Synb0-DisCo), for distortion correction when no
reverse phase-encoded scan exists.

Method and trained network: Schilling KG, Blaber J, Huo Y, et al. "Synthesized b0 for
diffusion distortion correction (Synb0-DisCo)." Magn Reson Imaging 64:62-70 (2019);
Schilling KG et al. "Distortion correction of diffusion weighted MRI without reverse
phase-encoding scans or field-maps." PLoS One 15(7):e0236418 (2020).
Network weights: github.com/MASILab/Synb0-DISCO, MIT licence (Vanderbilt University).

The network runs through ONNX Runtime; the original PyTorch checkpoints are read by a
restricted loader and converted once, so PyTorch is never needed.
"""
