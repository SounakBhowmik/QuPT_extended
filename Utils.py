# -*- coding: utf-8 -*-
import pennylane as qml
import pytket
from pytket.extensions.quantinuum import QuantinuumBackend
from pytket.utils import probs_from_counts
import numpy as np
import torch
import qnexus as qnx
import datetime

backend = QuantinuumBackend(device_name="H1-1E")

project = None
config = None

def get_expVal(probs):
    # probs : (k0, p0)   k0 = (0,1,....0), p0 = p(k0)
    num_wires = None
    exp_vals = None
    
    for key in probs.keys():
        if(num_wires is None):
            num_wires = len(key)
            exp_vals = np.zeros(num_wires)
        # exp_vals initiated to hold the expectation values in +1/-1 
        for i in range(num_wires):
            exp_vals[i] +=  probs[key] if(key[i]==0) else -1*probs[key]
    
    return torch.from_numpy(exp_vals)


def quantinuum_send_job(qasm_string):
    # initialize qnx
    project = qnx.projects.get_or_create(name="cross_talk_sim")
    qnx.context.set_active_project(project)
    config = qnx.QuantinuumConfig(device_name="H1-Emulator")    
    
    pytket_circuit = pytket.qasm.qasm.circuit_from_qasm_str(qasm_string, maxwidth=32)
    
    ### qnexus specific
    jobname_suffix = datetime.datetime.now().strftime("%Y_%m_%d-%H-%M-%S")
    ref = qnx.circuits.upload(circuit=pytket_circuit, name=f"vqc-{jobname_suffix}")
    
    # Compilation
    ref_compile_job = qnx.start_compile_job(
        programs=[ref],
        backend_config=config,
        optimisation_level=2,
        name=f"compilation-job-{jobname_suffix}",
    )
    
    qnx.jobs.wait_for(ref_compile_job)
    ref_compiled_circuit = qnx.jobs.results(ref_compile_job)[0].get_output()
    #compiled_circuit = ref_compiled_circuit.download_circuit()
    
    # Execution
    ref_execute_job = qnx.start_execute_job(
        programs=[ref_compiled_circuit],
        n_shots=[40],
        backend_config=config,
        name=f"execution-job-{jobname_suffix}",
    )
    
    qnx.jobs.wait_for(ref_execute_job)
    
    ref_result = qnx.jobs.results(ref_execute_job)[0]
    backend_result = ref_result.download_result()
    
    probs = backend_result.get_distribution()
    
    # compiled_circ = backend.get_compiled_circuit(pytket_circuit)
    
    
    # handle = backend.process_circuit(compiled_circ, n_shots = 1000)
    # result = backend.get_result(handle)
    # probs = probs_from_counts(result.get_counts())
    # the probs variable is a dictionary
    # the keys in here are tuples
    return backend_result, probs
    
    
    
    
def get_results(qnode, x, w):
    '''
        executes qnode(x, w)
        return is equivalent to 
    '''
    compiled_circuit = qml.compile(qnode)
    (compiled_tape,), _ = qml.workflow.construct_batch(compiled_circuit, level="device")(x, w) 
    qml_to_qasm_circuit = compiled_tape.to_openqasm()
    return get_expVal(quantinuum_send_job(qml_to_qasm_circuit))




