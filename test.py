import h5py

with h5py.File("JSPmodel.h5", "r") as f:
    print("Keys in HDF5 file:", list(f.keys()))
    print("Model config:", f.attrs.get("model_config"))