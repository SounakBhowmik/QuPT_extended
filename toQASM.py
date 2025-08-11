# -*- coding: utf-8 -*-
import pennylane as qml
import numpy as np

def custom_ry(theta, wires):
    return [
        qml.RX(-np.pi/2, wires=wires[0]),
        qml.RZ(theta, wires=wires[0]),
        qml.RX(np.pi/2, wires=wires[0])
    ]

custom_decomps = {qml.RY: custom_ry}
decomp_dev = qml.device("default.qubit", wires=[0, 1, 2, 3, 4], custom_decomps=custom_decomps)

@qml.qnode(decomp_dev)
def decomp_circ():
    qml.RX(0.5, wires=[0])
    qml.CZ(wires=[0, 4])
    qml.RY(0.2, wires=[1])
    return qml.probs()    

transpiled_circuit = qml.transforms.transpile(decomp_circ, coupling_map=[(0, 2), (1, 2), (2, 3), (2, 4)])

compiled_circuit = qml.compile(
    transpiled_circuit,
    pipeline=[
        qml.transforms.commute_controlled,
        qml.transforms.merge_rotations,
        qml.transforms.cancel_inverses,
    ],
    basis_set=["CNOT", "RX", "RZ"],
)

(compiled_tape,), _ = qml.workflow.construct_batch(compiled_circuit, level="device")()

qml_to_qasm_circuit = compiled_tape.to_openqasm()
print(qml_to_qasm_circuit)


#%%
import torch
from Utils import get_results
import pennylane as qml

@qml.qnode(qml.device('default.qubit'))
def Qcircuit(inputs, weights):
    '''
        attackciruit is the class non-instantiated
    '''
    input_dim = inputs.shape[-1]
    #qml.AngleEmbedding(features=inputs, wires=range(input_dim))
    #qml.StronglyEntanglingLayers(weights = weights, wires=range(input_dim))
    for i in range(input_dim):
        qml.X(wires=i)
    
    return [qml.expval(qml.PauliZ((i))) for i in range(input_dim)]

# Comment the rest of this block of code  
qnode = qml.QNode(Qcircuit, device=qml.device('default.qubit'))
x = torch.rand(4)
w = torch.rand(2,4,3)
qml.draw_mpl(qnode)(x, w)


res = get_results(qnode, x, w)##
print(res)
#%%
device = qml.device('default.qubit', wires=10, shots=10)

measurement0 = qml.measure(wires=0)
measurement1 = qml.PauliZ(wires=0)

@qml.qnode(device)
def circuit_measure():
    qml.Hadamard(0)
    return qml.sample(measurement0), qml.sample(measurement1)

result_measurement = circuit_measure()
print(result_measurement)





