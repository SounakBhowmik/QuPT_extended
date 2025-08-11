# -*- coding: utf-8 -*-

import pennylane as qml


CrossTalk_chain_length = 10

class ClassC():
    def __init__(self, wires, control):
        '''
        inputs: (range) wires: the wires where the attack circuit will be mounted
        
                (int) control: The ancilla qubits
        '''
        self.wires = wires
        self.control = control
    
    def apply(self):
        for i in self.wires:
            qml.ctrl(qml.Hadamard, (self.control), control_values=(1))(wires = i)
            
class   CrossTalk():
    def __init__(self, range_wires):
        self.wires = range_wires
        
    def apply(self):
        for i in range(0, len(self.wires), 2):
            if((i+1) < len(self.wires)):
                for _ in range(CrossTalk_chain_length):
                    qml.X(self.wires[i])
                    qml.CNOT([self.wires[i], self.wires[i+1]])
                    qml.CNOT([self.wires[i+1], self.wires[i]])
                    qml.X(self.wires[i])
                