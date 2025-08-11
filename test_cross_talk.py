# -*- coding: utf-8 -*-
import pennylane as qml
from Utils import quantinuum_send_job

QUBIT_VOLUME = 20
IDLE_QUBIT = 4
CROSS_TALK_CHAIN_LENGTH = 10

@qml.qnode(qml.device('default.qubit', wires = QUBIT_VOLUME))
def cross_talk_circuit():
    for _ in range(CROSS_TALK_CHAIN_LENGTH):
        for i in range(IDLE_QUBIT, QUBIT_VOLUME, 2):
            if((i+1) < QUBIT_VOLUME):
                qml.X(i)
                qml.CNOT([i, i+1])
                qml.CNOT([i+1, i])
                qml.X(i+1)
    return [qml.expval(qml.PauliZ(i)) for i in range(IDLE_QUBIT)]


def to_QASM(q_node = cross_talk_circuit):
    compiled_circuit = qml.compile(q_node)
    (compiled_tape,), _ = qml.workflow.construct_batch(compiled_circuit, level="device")()
    qml_to_qasm_circuit = compiled_tape.to_openqasm() 
    return qml_to_qasm_circuit


if __name__ == "__main__":
    total_number_of_experiments = 1
    q_node = qml.QNode(cross_talk_circuit, qml.device('default.qubit', wires = QUBIT_VOLUME))
    for exp in range(total_number_of_experiments):
        ckt = to_QASM(cross_talk_circuit)
        print(ckt)
        #print(f'exp: {exp} res--> {quantinuum_send_job(ckt)}')
        
        





          