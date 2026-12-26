

\# U-Net Flood Segmentation using Sentinel-1 and Sentinel-2



\*\*Project:\*\* DisasterLens  

\*\*Task:\*\* Build and Train the U-Net  

\*\*Contributor:\*\* Shannivetha



\## 1. Objective



Build and train separate U-Net models using PyTorch for flood segmentation from Sentinel-1 and Sentinel-2 satellite imagery.



\## 2. Dataset



Dataset: STURM-Flood  

Source: https://zenodo.org/records/12748983



The complete dataset contains thousands of satellite tiles. Due to local storage and CPU limitations, this implementation uses a selected subset.



| Sensor | Input channels | Training pairs | Validation pairs |

|---|---:|---:|---:|

| Sentinel-1 | 2 | 40 | 16 |

| Sentinel-2 | 9 | 40 | 16 |



Training and validation samples were separated by flood event to reduce event-level data leakage.



\## 3. Preprocessing



\- Read satellite images and masks using Rasterio.

\- Normalize each image band using its 2nd and 98th percentiles.

\- Convert the original masks into binary water/non-water labels.

\- Classes 1–5 are mapped to water.

\- Class 0 is mapped to non-water.

\- Class 99 is ignored during loss and IoU computation.



\## 4. Model Architecture



A lightweight U-Net architecture was implemented using PyTorch.



Architecture:

\- Encoder: Double convolution blocks.

\- Downsampling: Max pooling.

\- Bottleneck: 128 feature channels.

\- Decoder: Transposed convolutions.

\- Skip connections: Concatenate encoder and decoder features.

\- Output: One-channel flood segmentation logits.



Separate models are created for:

\- Sentinel-1: 2 input channels.

\- Sentinel-2: 9 input channels.



\## 5. Training Configuration



| Parameter | Value |

|---|---|

| Framework | PyTorch |

| Epochs | 10 |

| Batch size | 2 |

| Optimizer | Adam |

| Learning rate | 0.001 |

| Loss | Masked BCE + Dice |

| Device | CPU |

| Random seed | 42 |

| Validation metric | IoU |



NoData pixels (class 99) are excluded from both loss and validation IoU.



The best model checkpoint is selected using validation IoU.



\## 6. Experimental Results



| Sensor | Best validation IoU | Best epoch |

|---|---:|---:|

| Sentinel-1 | 0.4480 | 6 |

| Sentinel-2 | 0.6632 | 4 |



Sentinel-2 achieved a higher validation IoU on the selected subset. Sentinel-1 showed greater variation in validation performance across epochs.



These results are preliminary subset results and do not represent full-dataset performance.



\## 7. Output Files



The `outputs/` directory contains:



\- `Sentinel1\_best.pth`

\- `Sentinel2\_best.pth`

\- `Sentinel1\_history.csv`

\- `Sentinel2\_history.csv`

\- `Sentinel1\_training\_curves.png`

\- `Sentinel2\_training\_curves.png`



\## 8. How to Run



Install the required packages:



```bash

pip install torch numpy rasterio matplotlib nbformat jupyter

```



Place the selected dataset in the following structure:



```text

data/sturm\_flood/

├── Sentinel1/

│   ├── train/images/

│   ├── train/masks/

│   ├── val/images/

│   └── val/masks/

└── Sentinel2/

&#x20;   ├── train/images/

&#x20;   ├── train/masks/

&#x20;   ├── val/images/

&#x20;   └── val/masks/

```



Open the notebook from the repository root:



```bash

jupyter notebook Flood-Mapping/shannivetha627-tech/flood\_unet\_training.ipynb

```



Run the cells in order to reproduce the implementation and training.



\## 9. Limitations and Future Improvements



\- Only a selected subset of STURM-Flood was used.

\- Training was performed on CPU.

\- No independent test-set evaluation is claimed.

\- More flood events and tiles can improve generalization.

\- Further hyperparameter tuning and threshold analysis can be explored.



\## 10. References



Notarangelo, N., Wirion, C., and van Winsen, F. (2025).



STURM-Flood: A curated dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and Sentinel-2 imagery.



https://doi.org/10.1080/20964471.2025.2458714



