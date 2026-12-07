# References & Academic Bibliography: LabelGuard AI

**Project**: LabelGuard AI — Packaging Compliance Assistance System  
**Course**: CSE471 Deep Learning in Computer Vision  
**Document**: Verified Academic Literature, Datasets, and Regulatory Standards  
**Date**: November 20, 2026  

---

## 1. Deep Learning & Computer Vision Literature

### 1.1 Scene Text Detection & Differentiable Binarization
1. **Liao, M., Wan, Z., Yao, C., Chen, K., & Bai, X.** (2020).  
   *Real-time Scene Text Detection with Differentiable Binarization*.  
   In **Proceedings of the AAAI Conference on Artificial Intelligence** (AAAI 2020), Vol. 34, No. 07, pp. 11474–11481.  
   DOI: [10.1609/aaai.v34i07.7282](https://doi.org/10.1609/aaai.v34i07.7282) | arXiv: [1911.08947](https://arxiv.org/abs/1911.08947)  
   *Relevance*: Introduces DBNet and differentiable binarization, the foundational detection algorithm used in PP-OCRv5 Mobile.

2. **Liao, M., Zou, Z., Wan, Z., Yao, C., & Bai, X.** (2022).  
   *Real-Time Scene Text Detection with Differentiable Binarization and Adaptive Scale Fusion*.  
   **IEEE Transactions on Pattern Analysis and Machine Intelligence** (TPAMI), Vol. 45, No. 1, pp. 919–931.  
   DOI: [10.1109/TPAMI.2022.3155613](https://doi.org/10.1109/TPAMI.2022.3155613)  
   *Relevance*: Extended DBNet++ architecture incorporating Adaptive Scale Fusion (ASF) for enhanced multi-scale text detection.

### 1.2 PP-OCR Framework & Edge-Optimized Architectures
3. **Du, Y., Li, C., Guo, R., Yin, X., Liu, W., Zhou, J., Bai, Y., Yu, Z., Yang, Y., Dang, Q., & Wang, H.** (2020).  
   *PP-OCR: A practical ultra lightweight OCR system*.  
   **arXiv preprint** arXiv:2009.09941.  
   URL: [https://arxiv.org/abs/2009.09941](https://arxiv.org/abs/2009.09941)  
   *Relevance*: Establishes the lightweight two-stage OCR pipeline (text detection + direction classification + text recognition) optimized for practical industrial deployments.

4. **Du, Y., Li, C., Guo, R., Cui, C., Liu, W., Zhou, J., Lu, H., Yang, P., Liu, Q., Bai, Y., & Dang, Q.** (2021).  
   *PP-OCRv2: Bag of tricks for ultra lightweight OCR system*.  
   **arXiv preprint** arXiv:2109.03144.  
   URL: [https://arxiv.org/abs/2109.03144](https://arxiv.org/abs/2109.03144)  
   *Relevance*: Introduces Collaborative Mutual Learning (CML) and Residual Squeeze-and-Excitation Feature Pyramid Network (RSEFPN) neck used in PP-OCRv5.

5. **Cui, C., Guo, R., Lu, H., Shen, C., Du, Y., Liu, W., Zhou, J., Liu, Q., Yang, P., & Bai, Y.** (2021).  
   *PP-LCNet: A lightweight CPU convolutional neural network for computer vision*.  
   **arXiv preprint** arXiv:2109.15099.  
   URL: [https://arxiv.org/abs/2109.15099](https://arxiv.org/abs/2109.15099)  
   *Relevance*: Describes the depthwise-separable convolutional backbone family (`PPLCNetV3`) optimized using Depthwise Separable Convolutions, Squeeze-and-Excitation blocks, and large kernels for low-latency CPU/mobile inference.

### 1.3 Sequence Recognition & Vision-Language Modeling
6. **Shi, B., Bai, X., & Yao, C.** (2016).  
   *An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition*.  
   **IEEE Transactions on Pattern Analysis and Machine Intelligence** (TPAMI), Vol. 39, No. 11, pp. 2298–2304.  
   DOI: [10.1109/TPAMI.2016.2646371](https://doi.org/10.1109/TPAMI.2016.2646371) | arXiv: [1507.05717](https://arxiv.org/abs/1507.05717)  
   *Relevance*: Foundational CRNN (Convolutional Recurrent Neural Network) architecture with Connectionist Temporal Classification (CTC) loss for text sequence recognition.

7. **Du, Y., Chen, Z., Jia, C., Yin, X., Zheng, T., Li, C., Du, Y., & Bai, X.** (2022).  
   *SVTR: Scene text recognition with a single visual model*.  
   In **Proceedings of the Thirtieth International Joint Conference on Artificial Intelligence** (IJCAI 2022), pp. 884–890.  
   DOI: [10.24963/ijcai.2022/124](https://doi.org/10.24963/ijcai.2022/124) | arXiv: [2205.00159](https://arxiv.org/abs/2205.00159)  
   *Relevance*: Transformer-based single-visual-model text recognition used for high-accuracy recognition of degraded packaging text.

---

## 2. Dataset Attribution

8. **Ghosal, S., et al.** (2023).  
   *Food Packaging OCR Dataset*.  
   **Mendeley Data**, Version 2.  
   DOI: [10.17632/3cpx2fmn3r.2](https://doi.org/10.17632/3cpx2fmn3r.2)  
   Direct Repository URL: [https://data.mendeley.com/datasets/3cpx2fmn3r/2](https://data.mendeley.com/datasets/3cpx2fmn3r/2)  
   License: Creative Commons Attribution 4.0 International (CC BY 4.0).  
   *Description*: 10,920 retail food packaging images annotated with 280,757 quadrilateral text polygons across training (8,736), validation (1,092), and test (1,092) splits.

---

## 3. Official Regulatory Standards & Statutory Mandates (India)

9. **Food Safety and Standards Authority of India (FSSAI)** (2011).  
   *Food Safety and Standards (Packaging and Labelling) Regulations, 2011*.  
   Ministry of Health and Family Welfare, Government of India.  
   Official Portal: [https://www.fssai.gov.in](https://www.fssai.gov.in)  
   *Key Provisions*: Mandates vegetarian/non-vegetarian logos, ingredient ordering, nutritional fact panels, and FSSAI 14-digit license number display.

10. **Food Safety and Standards Authority of India (FSSAI)** (2020).  
    *Food Safety and Standards (Labelling and Display) Regulations, 2020*.  
    Gazette of India, Extraordinary, Part III, Section 4. Ministry of Health and Family Welfare, Government of India.  
    Official Notification: No. F. No. 1-94/FSSAI/SP(L&C/A)/2009.  
    *Key Provisions*: Specifies minimum font sizes for declaration panels, mandatory allergen declaration formatting, added sugar declarations, and nutritional value per serve.

11. **Ministry of Consumer Affairs, Food and Public Distribution** (2011).  
    *Legal Metrology (Packaged Commodities) Rules, 2011* (as amended).  
    Department of Consumer Affairs, Government of India.  
    Official Portal: [https://consumeraffairs.nic.in](https://consumeraffairs.nic.in)  
    *Key Provisions*: Enforces declarations of Maximum Retail Price (inclusive of all taxes), Net Quantity in standard metric units, Month and Year of Manufacture/Packaging, and consumer grievance contact details.

---

## 4. Software Libraries & Upstream Repositories

12. **PaddlePaddle / PaddleOCR Authors** (2024).  
    *PaddleOCR: Awesome multilingual OCR toolkits based on PaddlePaddle*.  
    GitHub Repository: [https://github.com/PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)  
    Pinned Commit: `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`  
    License: Apache License 2.0.

13. **FastAPI Framework** (2024).  
    *FastAPI: High performance, easy to learn, fast to code, ready for production*.  
    Documentation & Repository: [https://fastapi.tiangolo.com](https://fastapi.tiangolo.com)  
    License: MIT License.

14. **Pillow (PIL Fork)** (2024).  
    *Pillow: The friendly Python Imaging Library fork*.  
    Documentation: [https://pillow.readthedocs.io](https://pillow.readthedocs.io)  
    License: HPND License.
