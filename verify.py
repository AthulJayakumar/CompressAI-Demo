import sys, torch, torchvision
print("Python:", sys.version.split()[0])
print("Torch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))
    x = torch.randn(1024,1024, device="cuda")
    y = x @ x.T
    print("GPU test OK. y sum:", float(y.sum().item()))
else:
    x = torch.randn(1024,1024)
    y = x @ x.T
    print("CPU test OK. y sum:", float(y.sum().item()))
