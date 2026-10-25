# Quantization loaders and dequantization kernels.
#
# * nvfp4_qtypes.py   - vendored Wan2GP shared/qtypes/nvfp4.py (NVFP4WeightTensor, QLinearNVFP4, LUT + reference chains)
# * nvfp4_kmajor.py   - K-major transposed dequantizer feeding rocBLAS x @ Wt GEMMs at 83-106 TFLOP/s
#
# GGUF and int8_convrot loaders land here in a later milestone.
