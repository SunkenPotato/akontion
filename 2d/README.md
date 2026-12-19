# 2D implementation
In the current folder, you will find a version of the neural network built to function for 2D rays. 

## Features
- [x] Model evaluation (`evaluate.py`)
- [ ] Ionosphere parametrization within the model
- [ ] ...

## Usage

>[!NOTE] 
> A python virtual environment is required.

To train the model, you must first generate training data using `gendata.py`. This will save training data to `data.npz`.
After this, you will need to actually train the model if a `model.pt` file is not present. You can do this with 
`python3 train.py model.pt`.

Running the `evaluate.py` script will present metrics concerning the model.