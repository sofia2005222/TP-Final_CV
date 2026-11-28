# Estado del arte (bibliografía principal)

- **Ramachandran et al. (2024). "Deep learning for detecting and characterizing oil and gas well pads in satellite imagery." *Nature Communications* 15.** DOI: 10.1038/s41467-024-50334-9. Stanford. Detectan locaciones y tanques con deep learning en las cuencas Permian y Denver-Julesburg, arman datasets etiquetados y estudian la generalización a regiones nuevas. Es la referencia metodológica principal. (Su motivación es medir emisiones de metano; nosotras tomamos la metodología y la aplicamos con foco comercial.)
- **Ronneberger et al. (2015). "U-Net: Convolutional Networks for Biomedical Image Segmentation." MICCAI.** Arquitectura base.
- **Caye Daudt, Le Saux, Boulch y Gousseau (2018). "Urban change detection for multispectral earth observation using convolutional neural networks." IGARSS.** Dataset OSCD: pares de imágenes Sentinel-2 de 24 ciudades con máscaras de cambio.
- **Caye Daudt, Le Saux y Boulch (2018). "Fully convolutional siamese networks for change detection." ICIP.** Fusión temprana contra redes siamesas (FC-Siam-conc y FC-Siam-diff) sobre OSCD. Nuestra siamesa sigue FC-Siam-diff.
- Existe un modelo preentrenado de ESRI ("Well Pad Detection – Permian Basin") que funciona con Sentinel-2. Requiere ArcGIS; si fuera accesible, sería una línea de base para comparar.

