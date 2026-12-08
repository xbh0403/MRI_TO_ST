# Developmental Mouse Brain Common Coordinate Framework version 1 (DevCCFv1) Data Download
[![Static Badge](https://img.shields.io/badge/DOI-10.6084/m9.figshare.26377171-blue)](https://doi.org/10.6084/m9.figshare.26377171)
[![Static Badge](https://img.shields.io/badge/RRID:-SCR_025544-yellow)](https://rrid.site/data/source/nlx_144509-1/search?q=developmental%20atlas%20mouse&l=developmental%20atlas%20mouse)
[![CC BY 4.0][cc-by-shield]][cc-by]


## AGES INGLUDED: 
Embryonic day (E)11.5, 13.5, 15.5, 18.5, Postnatal day (P)4, P14, P56
<br /><br />

## DevCCFv1 DATA DOWNLOAD ELEMENTS
| Element | Generic Example | Specific Example
|---|---|---|
| DevCCF Ontology | ("DevCCFv1\DevCCFv1_OntologyStructure.xlsx") |
| DevCCF Templates | ("DevCCFv1\[Age]\[Age]_[Modality]_[Resolution].nii.gz" |[e.g. "DevCCFv1\P56\P56_MRI-adc_50um.nii.gz"]) |
| DevCCF Annotations | ("DevCCFv1\[Age]\[Age]_DevCCF_Annotations_[Resolution].nii.gz" |[e.g. "DevCCFv1\P56\P56_DevCCF Annotations_50um.nii.gz"]) |
| DevCCF Masks | ("DevCCFv1\[Age]\[Age]_MRI[Brain/Head]_[Resolution].nii.gz" | [e.g. "DevCCFv1\P56\P56_MRI-MaskBrain_50um.nii.gz"]) |
| DevCCF Stereotaxic Coordinates | ("DevCCFv1\[Age]\[Age]_StereotaxicCoords_[Resolution].nii.gz" | [e.g. "DevCCFv1\P56\P56_StereotaxicCoords_50um.nii.gz"]) |
| DevCCF Extra Datasets | ("DevCCFv1\[Age]\Extras" | [e.g. "DevCCFv1\P56\Extras"]) |
| ITK-SNAP Label Definitions | ("DevCCFv1\ITK-SNAP Label Definitions\[DevCCFv1/CCFv3/MolecularAtlas]_ITK-SNAP_label.txt") |
| CCFv3 16 bit depth Ontology | ("DevCCFv1\CCFv3_OntologyStructure_u16.xlsx") |
| CCFv3 Template warped to DevCCF P56 Template | ("DevCCFv1\P56\P56_CCFv3_20um.nii.gz") |
| CCFv3 Annotations warped to DevCCF P56 Template | ("DevCCFv1\P56\P56_CCFv3_Annotation_20um.nii.gz") |
| Molecular Atlas Annotations warped to DevCCF P56 Template | ("DevCCFv1\P56\P56_MolecularAtlas_Annotations_20um.nii.gz") |




## ABBREVIATIONS
| Abbreviation | Full Name |
|---|---|
| **DevCCF** | Developmental Mouse Brain Common Coordinate Framework |
| **epDevAtlas** | Early Postnatal Developmental Mouse Brain Atlas |
| **MRI** | Magnetic Resonance Imaging |
| **LSFM** | Light Sheet Fluorescence Microscopy |
| **STPT** | Serial Two Photon Tomography |
| **CCFv3** | Allen Institute Adult Mouse Brain Common Coordinate Framework |
| **ADC** | Apparent Diffusion Coefficient |
| **DWI** | Diffusion Weighted Imaging |
| **FA** | Fractional Anisotropy |
| **T2w** | T2-weighted |
| **MTR** | Magnetization Transfer Ratio |
| **DOI** | DataCite Digital Object Identifier |
| **P**# | Postnatal Day (Age post birth as prefix to number) |
| **E**# | Embryonic Day (Age post conception as prefix to a number) |


## ORGANIZATION OF CONTENTS / LIST OF ELEMENTS / TOOLS
- Data folders are labeled by Age
- Example Data Folder Contents:
    - MRI template from at least 4 contrasts (ADC, DWI, FA, T2w)
    - LSFM template registered to MRI morphology
    - Masks designating Brain from background (and head if relevant)
    - DevCCF Annotation files
    - Extras Folder containing additional files (e.g. additional MRI contrast template, epDevCCF templates aligned to MRI)
- Data files within each 'Age' folder are labeled by Age, Template, Modality, and Isotropic Resolution and can be overlayed in the same physical morphology.
    | P56 DATA | DATA DESCRIPTION |
    |---|---|
    | "P56_CCFv3_20um.nii.gz" | P56 CCFv3 Template warped to DevCCF at 20 micron isotropic resolution |
    | "P56_CCFv3_Annotation_20um.nii.gz" | P56 CCFv3 Annotations warped to DevCCF at 20 micron isotropic resolution |
    | "P56_DevCCF_Annotations_20um.nii.gz" | P56 DevCCF Annotations at 20 micron isotropic resolution |
    | "P56_DevCCF_Annotations_50um.nii.gz" | P56 DevCCF Annotations at 50 micron isotropic resolution |
    | "P56_LSFM_20um.nii.gz" | P56 DevCCF LSFM Template at 20 micron isotropic resolution |
    | "P56_MolecularAtlas_Annotations_20um.nii.gz" | P56 Molecular Atlas Annotations warped to DevCCF at 20 micron isotropic resolution |
    | "P56_MRI-adc_50um.nii.gz" | P56 DevCCF MRI ADC Template at 50 micron isotropic resolution |
    | "P56_MRI-dwi_50um.nii.gz" | P56 DevCCF MRI DWI Template at 50 micron isotropic resolution |
    | "P56_MRI-fa_50um.nii.gz" | P56 DevCCF MRI FA Template at 50 micron isotropic resolution |
    | "P56_MRI-MaskBrain_50um.nii.gz" | P56 DevCCF MRI Brain Mask (used to extract the brain only) at 50 micron isotropic resolution |
    | "P56_MRI-T2_50um.nii.gz" | P56 DevCCF MRI T2 Template at 50 micron isotropic resolution |
    | "P56_StereotaxicCoords_50um.nii.gz" | P56 DevCCF Stereotaxic Coordinates Grid (can be overlayed on DevCCF) at 50 micron isotropic resolution |
    | "Extras" Folder | Additional Images aligned to the given space |

---

## LICENSE    [![CC BY 4.0][cc-by-shield]][cc-by]  
This work is licensed under a
[Creative Commons Attribution 4.0 International License][cc-by].
 
[![CC BY 4.0][cc-by-image]][cc-by]

[cc-by]: http://creativecommons.org/licenses/by/4.0/
[cc-by-image]: https://i.creativecommons.org/l/by/4.0/88x31.png
[cc-by-shield]: https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg

## CONDITIONS FOR USE
The DevCCF is a [Brain Initiative Cell Census Network](https://biccn.org/) (BICCN) resource.

BICCN data, tools, and resources, including the DevCCF are generally released under the [![CC BY 4.0][cc-by-shield]][cc-by]   Creative Commons Attribution 4.0 International Public License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/legalcode) (“CC BY 4.0 License”). Under the  CC BY 4.0 License external data users may freely download, analyze and publish results based on any BICCN open-access data and tools as soon as they are released, provided they give appropriate credit, a link to the license, and indicate if changes were made.  The CC BY 4.0 License applies to all open-access datasets generated by individual members of the Network, regardless of type or size.

Researchers using unpublished BICCN data are encouraged to contact the data producers to discuss possible coordinated publications; however, this is optional. The Network will continue to publish the results of its own analysis efforts in independent publications.


## CITATION INFORMATION
Please cite both the DevCCF Manuscript and Dataset if using the DevCCF in your work.
- DevCCF manuscript Preprint: [![Static Badge](https://img.shields.io/badge/DOI-10.1101/2023.09.14.557789v1-blue)](https://www.biorxiv.org/content/10.1101/2023.09.14.557789v1) (See nature Communications for final publication)
- DevCCFv1 Data Download: [![Static Badge](https://img.shields.io/badge/DOI-10.6084/m9.figshare.26377171-blue)](https://doi.org/10.6084/m9.figshare.26377171)
- Unwarped LSFM Template Download: [![Static Badge](https://img.shields.io/badge/DOI-10.6084/m9.figshare.26492122-blue)](https://doi.org/10.6084/m9.figshare.26492122)

We require that researchers who use BICCN datasets (published or unpublished) in any tools, web applications, presentations, and publications cite and acknowledge the BICCN and BICCN production laboratory(s) for referenced dataset(s).


---


## RELATED LINKS

**DevCCFv1 Generation Code**:     
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.12853683.svg)](https://doi.org/10.5281/zenodo.12853683)

**DevCCF Interactive Viewer**:    
[![Static Badge](https://img.shields.io/badge/DevCCF%20Interactive%20Viewer-kimlab.io/brain--map/DevCCF/-yellow)](https://kimlab.io/brain-map/DevCCF/)



## YONGSOO KIM LAB ATLASES
- Unified Anatomical Atlas:       https://kimlab.io/brain-map/atlas/
- Oxytocin Receptor Expression:   https://kimlab.io/brain-map/OTR/
- Oxytocin Wiring:                https://kimlab.io/brain-map/ot_wiring/
- Brain Vasculature:              https://kimlab.io/brain-map/nvu/
- DevCCF:                         https://kimlab.io/brain-map/DevCCF/
- epDevAtlas:                     https://kimlab.io/brain-map/epDevAtlas/


## SUPPORT
This work was supported by National Institutes of Health grants RF1MH12460501, R01NS108407, R01MH116176 (to Yongsoo Kim), and R01EB031722 (to James C. Gee). The contents are solely the responsibility of the authors and do not necessarily represent the views of the funding agency.


## RELEASE NOTES
### DevCCFv1 Updates:
- This update is paired with the Kronman et al (2024) DevCCF Nature Communications Manuscript
- DevCCF_OntologyStructure_v4 has columns for each age denoting included ROIs. 
- Addition of P56, P14, and P04 stereotaxic coordinates files
- ITK-SNAP Labels for DevCCF, CCFv3 updated to include segmentation abbreviation and full name
- Addition of MolecularAtlas Annotations in DevCCF space
- DevCCF Ontology minor cell formatting updates
- Whole brain DevCCF Annotations (from hemisphere)
- Annotation voxel resolution corrected from MRI resolution to 20um
- CCFv3 Annotations updated to 16bit labels from Kim Lab
- E11.5 Templates & Labels centered
- Added Symmetric Version of Annotations
  
<br />

---
---
---