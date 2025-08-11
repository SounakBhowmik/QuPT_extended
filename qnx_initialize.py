# -*- coding: utf-8 -*-

import qnexus as qnx
import datetime

def start_qnx(backend_name = "H1-Emulator"):
    project = qnx.projects.get_or_create(name="QuPT")
    jobname_suffix = datetime.datetime.now().strftime("%Y_%m_%d-%H-%M-%S")
    
    
    config = qnx.QuantinuumConfig(device_name=backend_name)
    