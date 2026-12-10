# MPLC Alignment Project

**Estimating the misalignments of a multi-plane light converter by back-propagating through a differentiable optical simulator.**

MPhys Physics project, University of Exeter (2025–2026). *Simulation only: no lab data.*

![Schematic of a 4-plane MPLC: a beam passes four phase masks, each with possible ΔX, ΔY and ΔZ misalignment, before reaching a camera](Misalignments.png)

## What it does

A multi-plane light converter (MPLC) reshapes light by passing it through a series of phase masks with free-space propagation between them. MPLCs are used, for example, to multiplex spatial modes for fibre communications. They only work well if every plane is accurately aligned.

This notebook:

1. **Simulates** a batch of misaligned 4-plane MPLCs in PyTorch, using angular-spectrum scalar diffraction.
2. **Estimates 42 unknown misalignment parameters** by fitting the simulated output intensities to "measured" ones with gradient descent through the simulator. The parameters are 4 plane spacings, 5 lateral x-offsets, 5 lateral y-offsets, and 28 Zernike aberration coefficients (7 per mask).
3. **Designs phase masks** with the Gerchberg–Saxton algorithm to turn a Gaussian beam into an image (the University of Exeter logo), and compares three smoothing strategies.
4. **Validates** the result by simulating the image-forming MPLC with no misalignment, with the true misalignment, and with the estimated correction applied.

## Results (from the saved run)

| Quantity | True misalignment (this run) | Error after fitting |
| --- | --- | --- |
| Plane spacings | up to 7.9 mm from nominal | ≤ 0.27 mm |
| Lateral offsets (x and y) | up to 96 µm | ≤ 2.8 µm |

- The loss fell from 0.94 to about 9 × 10⁻⁴ over 1,000 steps.
- Phase-mask design for a perfectly aligned system reached a Pearson correlation of 0.977 with the target image.
- Applying the estimated correction raised the output-image Pearson correlation from 0.345 to 0.958 in the validation run.

| Phase-mask algorithm (300 iterations) | Pearson correlation | Phase roughness (rad) |
| --- | --- | --- |
| Plain Gerchberg–Saxton | 1.000 | 2.14 |
| Sigma-annealed Gerchberg–Saxton | 0.978 | 1.08 |
| Gerchberg–Saxton + Tikhonov (λ = 0.5) | 0.973 | 1.22 |

Annealing halves mask roughness, which makes the masks less sensitive to misalignment, for about a 2% loss in correlation.

The misalignments are drawn at random without a fixed seed, so each run gives different numbers.

![Loss against optimisation step, log scale](loss_curve.png)

![Estimated lateral y-offsets converging to their ground-truth values](convergence_delta_y.png)

![Simulated output without misalignment, with the estimated misalignment, and the "real" (ground-truth) output](output_comparison.png)

## Method

**Simulated system**

| Setting | Value |
| --- | --- |
| Wavelength | 633 nm |
| Grid | 200 × 200 pixels, 10.8 µm pitch |
| Plane spacings | 30, 30, 30 mm; camera 120 mm after the last mask |
| Input beam waist | 300 µm (Hermite–Gaussian modes supported; HG₀₀, a plain Gaussian, by default) |
| Batch | 42 MPLCs with the same misalignments but different phase-mask settings |

**Ground-truth misalignments** are drawn uniformly at random:

- plane spacings: ±10 mm
- lateral offsets: ±100 µm
- Zernike defocus and astigmatism: ±0.5
- coma and trefoil: ±50 (in the code's coefficient units)

Tilts are set to zero, because a tilt cannot be distinguished from a lateral offset.

**Fitting.** The loss is the summed squared difference between simulated and ground-truth output intensities across the batch. Adam optimises 10 parameter groups, each with its own learning rate:

| Parameter group | Learning rate |
| --- | --- |
| Spacings | 1 × 10⁻⁴ |
| Lateral offsets | 2 × 10⁻⁵ |
| Second-order Zernike | 2 × 10⁻² |
| Third-order Zernike | 5 |

Every learning rate follows a cosine decay to 10% of its starting value over 1,001 steps.

**Phase masks.** The masks come from Gerchberg–Saxton iterations, smoothed in the phasor domain so that phase wrapping is handled correctly. Sigma annealing runs from 5 to 0.7 pixels; the Tikhonov variant uses a proximal step on the phase gradient.

## How to run

```bash
git clone https://github.com/rt56794-ui/MPLC_Alignment_Project.git
cd MPLC_Alignment_Project
pip install torch numpy scipy matplotlib pillow jupyter
jupyter notebook MPLCOptimiserandValidation.ipynb
```

Run the cells in order:

| Cell | What it does | Runs on |
| --- | --- | --- |
| 1 | Forward model and field plots | GPU (If available) |
| 2 | Misalignment fitting | GPU (If available) |
| 3 | Convergence plots | CPU (Matplotlib) |
| 4 | Phase-mask design | CPU (NumPy) |
| 5 | Validation | CPU (NumPy) |
| 6 | Smoothing-algorithm comparison | CPU (NumPy) |

Cells 4 to 6 save `mplc_image_output.png`, `ValidationRun.png` and `mplc_algorithm_comparison.png` to the working folder.

To use a different target image, change the file name in cell 4. `FourSpotOutput.png` and `ThumbsUp.png` are included.

**Hardware.** The notebook picks the best available device automatically:

1. NVIDIA (CUDA) or AMD (ROCm) GPU
2. Apple Silicon GPU (MPS)
3. Intel GPU (XPU)
4. CPU

The saved run used an Apple Silicon GPU (MPS), with Python 3.12. The PyTorch part runs in single precision (float32 / complex64), PyTorch's default, which is also the highest precision MPS supports. Cells 4 to 6 use NumPy in double precision.

## Limitations

- Simulation only: the "measured" outputs come from the same model, with no camera noise or model mismatch.
- Tilts are not estimated (see above).
- Results vary between runs because no random seed is set.

## Author

Liam Turner, MPhys Physics, University of Exeter. [LinkedIn](https://www.linkedin.com/in/liam-turner-7272ab219/)
