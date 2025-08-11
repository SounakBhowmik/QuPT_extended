# -*- coding: utf-8 -*-


# import pennylane as qml
# from qiskit_ibm_runtime.fake_provider import FakeManilaV2
# backend = FakeManilaV2()

# dev = qml.device('qiskit.remote', wires=5, backend=backend)

# @qml.qnode(dev)
# def circuit(x, y, z):
#     qml.RZ(z, wires=[0])
#     qml.RY(y, wires=[0])
#     qml.RX(x, wires=[0])
#     qml.CNOT(wires=[0, 1])
#     return qml.expval(qml.PauliZ(wires=1))


# print(circuit(0.1, 0.25, 0.36))


#%%

#from main import GLOBAL_DEBUG_ENABLED

import torch
import torch.nn as nn
import pennylane as qml
import torch.nn.functional as F
import time
from Attacks import ClassC, CrossTalk
from qiskit_ibm_runtime import QiskitRuntimeService
import Utils

QiskitRuntimeService.save_account(channel='ibm_quantum', 
                                  instance='ibm-q-ornl/ornl/csc518', 
                                  token='80f7c13f8d29926ca9a69984880855d0d8d62c1326bffde1d4ec3b047b4b68ef11c12b4fb0dccff427a6eff1ca68638b6960b831db1e65215de5749d5f9d7ee8',
                                  overwrite=True)

from qiskit_ibm_runtime.fake_provider import FakeAuckland
ibm_backend = FakeAuckland()


CROSS_TALK = True
ATTACK_CIRCUIT = ClassC
Qubit_VOLUME = 20
TRIGERRED = False
TEST_TRIGGER = False

#IBM_DEVICE = qml.device('qiskit.remote', wires=Qubit_VOLUME, backend=ibm_backend)

def Qcircuit(inputs, weights):
    '''
        attackciruit is the class non-instantiated
    '''
    input_dim = inputs.shape[-1]
    if(TEST_TRIGGER): 
        qml.X(input_dim)
    qml.AngleEmbedding(features=inputs, wires=range(input_dim))
    qml.StronglyEntanglingLayers(weights = weights, wires=range(input_dim))
    

    # Attack circuit to be trigurred only if the control qubit (input_dim) is |1>
    ac = ATTACK_CIRCUIT(wires = range(input_dim), control = input_dim)
    ac.apply()
    
    # Implement cross tralk attack
    if(CROSS_TALK):
        cross_tralk_circuit = CrossTalk(range(input_dim+1, Qubit_VOLUME, 1))
        cross_tralk_circuit.apply()
    
    return [qml.expval(qml.PauliZ((i))) for i in range(input_dim)]

# Comment the rest of this block of code  
# qnode = qml.QNode(Qcircuit, device=qml.device('default.qubit'))
# x = torch.rand(4)
# w = torch.rand(2,4,3)
# qml.draw_mpl(qnode)(x, w)


#%%
class Qlinear(nn.Module):
    '''
        The very basic implementation of the class Qlinear
    '''
    
    def __init__(self, input_dim, output_dim, n_layers, inferencing=False, use_quantinuum = True):
        
        if(output_dim > input_dim): 
            raise ValueError('output_dim can only be less than or equal to the input_dim')
        super(Qlinear, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
                
        self.device = qml.device('default.qubit')
        self.use_quantinuum = use_quantinuum
        
        weight_shape = {'weights': (n_layers, input_dim, 3)} # specifically for strongly entagled layers
        self.qnode = qml.QNode(Qcircuit, device=self.device)
        self.qlayer = qml.qnn.TorchLayer(self.qnode, weight_shape)
        
    def forward(self, x):
        return self.qlayer(x)[:, :self.output_dim] if self.training else self.forward_inf(x)
     
    def forward_inf(self, x):
        # this forward function is to be used while inferencing
        '''
            get the parameters: qtl.weights[0] : torch.tensor
            inputs: x
            use self.qlayer.qnode to get the openqasm circuit
        '''
        if(not self.use_quantinuum):
            return self.qlayer(x)[:, :self.output_dim]
        # x should come in batch
        res = torch.empty(0)
        if(len(x.shape) == 2):
            # batch --> iterate over the datapoints 
            # recombine the results 
            for data in x:
                res = torch.cat((res, Utils.get_results(self.qnode, data, self.qlayer.weights).unsqueeze(0)))
                #print(res.shape)
        else:
            if(len(x.shape) > 2):
                raise ValueError('input dimension can not be more than 2')
            else:
                res = Utils.get_results(self.qnode, data, self.qlayer.weights)
        print(f"res has a shape of {res.shape}")     
        return res[:, :self.output_dim] # the return will be a tensor
        
        
        
        
        
#%% 

class QNN(nn.Module):
    def __init__(self):
        super(QNN, self).__init__()
        self.qlinear = Qlinear(input_dim=4, output_dim=3, n_layers=10)
    
    def forward(self, x):
        x = F.softmax(self.qlinear(x), dim=1)
        return x
#%%
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 3)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x = F.softmax(x, dim=1)
        return x
        
#%%
def save_model(model,  path=None):
    model_path = f"models/{time.time()}.qnn.pth" if path == None else path
    torch.save(model.state_dict(),  model_path)
    print('Model saved.')
    return model_path
    
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
