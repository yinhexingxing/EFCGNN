## Summation Algorithm
We used the summation algorithm from PotNet.
```
cd functions/gsl/lib
```
Then edit ```~/.bashrc``` by adding
```
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:TARGET_PATH/lib/
```
for example: LD_LIBRARY_PATH=$LD_LIBRARY_PATH:efcgnn/functions/gsl/lib/
```
source ~/.bashrc
```
Now we back to ```functions``` directory and run
```
pip install Cython
python setup.py build_ext --inplace
```
A simple way to test if it is successfully installed is to run below in the root directory.
```
python test_algorithm.py
```
```
Error upper bound for 0 vector is 1.914046956851604e-05
[6.02681204]
Error upper bound for 0 vector is 0.01040593534803094
[25.39268269]
[1.87158531]
```

##  Requirements
```
conda create -n efcgnn python=3.9
conda activate efcgnn
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.6 -c pytorch -c nvidia
pip install torch-scatter==2.1.0 torch-sparse==0.6.16 torch-cluster==1.6.0 torch-spline-conv==1.2.1 -f https://data.pyg.org/whl/torch-1.13.1%2Bcu116.html
pip install torch-geometric==2.3.1
pip install jarvis-tools==2022.9.16
pip install pytorch-ignite==0.4.13
pip install pandas==2.0.2
pip install numpy==1.24.3
pip install dgl==1.1.1
pip install pandarallel
pip install periodictable==1.6.1
pip install pydantic==1.10.2
pip install pyyaml
pip install tensorboard==2.13.0
```

## Train Models
```
python main.py --config configs/efcgnn.yaml
```
## Evaluate Models
```
python main.py --config configs/efcgnn.yaml  --checkpoint output/checkpoint/xxx --testing
```
We provide pretrained models for the tasks of formation energy and Ehull on the JARVIS dataset.
```
output/checkpoint/
```
## Reminder
If you encounter any issues with ```pandarallel```, please comment out lines ```23, 28, 279, and 339``` in ```data.py```,
and use lines ```280 and 340``` for data processing instead.