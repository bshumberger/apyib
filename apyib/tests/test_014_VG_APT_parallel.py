import psi4
import numpy as np
import apyib
import pytest
from ..data.molecules import *

def test_parallel_rhf_vg_apt():
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-6G',
                  'method': 'RHF',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 6.743616471627435e+00, -6.756986186365436e-11,  7.832063220955714e-13],
     [-4.018186511517134e-11,  7.397291754065713e+00,  2.861150047311786e-12],
     [-3.972699169530089e-14, -2.533114408198812e-15,  8.298847296853211e+00],
     [ 5.087710943149175e-01, -4.146033992074074e-01,  5.693830826608728e-13],
     [-4.159634262254959e-01,  5.127757512886825e-01,  6.462243721049118e-13],
     [-8.395550759873335e-14, -3.313684574632568e-14,  7.921897971562962e-01],
     [ 5.087710943551254e-01,  4.146033992238530e-01, -7.037489383592156e-13],
     [ 4.159634262571429e-01,  5.127757512159606e-01, -3.686945247916614e-13],
     [ 1.201479612541332e-13,  3.468740297372424e-14,  7.921897971563998e-01]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001)
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

def test_mp2_vg_apt():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-6G',
                  'method': 'MP2',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 8.572396770530035e-01, -7.559430868258476e-04, -2.642168437697568e-01],
     [ 1.611207360840840e-02,  9.920446590886923e-01, -6.822165921978578e-03],
     [-2.700847435341381e-01,  1.226343131510618e-02,  5.812264686321112e-01],
     [ 8.646843766547287e-01, -3.168781106529372e-03, -2.486722511965976e-01],
     [-2.002206176996521e-02,  1.001210721896598e+00, -2.593981450432889e-02],
     [-2.719394507732442e-01,  1.494149156158541e-02,  5.861936044684426e-01],
     [ 8.646843766372080e-01, -3.168781103904152e-03,  2.486722512510167e-01],
     [-2.002206177920077e-02,  1.001210721897973e+00,  2.593981451158348e-02],
     [ 2.719394507761185e-01, -1.494149156400778e-02,  5.861936044403562e-01],
     [ 8.572396770305324e-01, -7.559430889218474e-04,  2.642168437336123e-01],
     [ 1.611207361557041e-02,  9.920446590869469e-01,  6.822165910867008e-03],
     [ 2.700847434544701e-01, -1.226343130344240e-02,  5.812264689891309e-01]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001, normalization='intermediate')
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

def test_mp2_vg_apt_full_norm():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-6G',
                  'method': 'MP2',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 8.588933759284846e-01, -7.471864363987897e-04, -2.611572889862127e-01],
     [ 1.592543548965695e-02,  9.921368117126759e-01, -6.743315545857633e-03],
     [-2.669561513063203e-01,  1.212137487927043e-02,  5.860754089583907e-01],
     [ 8.662518380440263e-01, -3.132074760792831e-03, -2.457905426708449e-01],
     [-1.979013135378825e-02,  1.001196697205394e+00, -2.563943868650645e-02],
     [-2.687893740934226e-01,  1.476841316435276e-02,  5.909890559215814e-01],
     [ 8.662518380267086e-01, -3.132074758198009e-03,  2.457905427246329e-01],
     [-1.979013136291682e-02,  1.001196697206753e+00,  2.563943869367769e-02],
     [ 2.687893740962636e-01, -1.476841316674711e-02,  5.909890558938196e-01],
     [ 8.588933759062738e-01, -7.471864384705286e-04,  2.611572889504862e-01],
     [ 1.592543549673600e-02,  9.921368117109507e-01,  6.743315534874257e-03],
     [ 2.669561512275753e-01, -1.212137486774174e-02,  5.860754093112697e-01]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001)
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

def test_cid_vg_apt():
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-6G',
                  'method': 'CID',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 6.7501344718e+00, -1.e-10,            0.          ],
     [-0.          ,     7.4119795242e+00,    0.          ],
     [-0.          ,     0.          ,         8.3259647058e+00],
     [ 4.921612023e-01, -4.350821212e-01,     0.          ],
     [-4.326121403e-01,  4.907034685e-01,     0.          ],
     [-0.          ,    -0.          ,         7.761188535e-01],
     [ 4.921612023e-01,  4.350821212e-01,    -0.          ],
     [ 4.326121404e-01,  4.907034684e-01,    -0.          ],
     [ 0.          ,     0.          ,         7.761188535e-01]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001, normalization='intermediate')
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

def test_cid_vg_apt_full_norm():
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-6G',
                  'method': 'CID',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 6.8050179446e+00, -1.e-10,            0.          ],
     [-0.          ,     7.4367875254e+00,    0.          ],
     [-0.          ,    -0.          ,         8.3116511059e+00],
     [ 5.144611666e-01, -4.153826889e-01,     0.          ],
     [-4.136154915e-01,  5.135738747e-01,     0.          ],
     [-0.          ,    -0.          ,         7.859498109e-01],
     [ 5.144611666e-01,  4.153826889e-01,    -0.          ],
     [ 4.136154916e-01,  5.135738746e-01,    -0.          ],
     [ 0.          ,     0.          ,         7.859498109e-01]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001)
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

def test_cisd_vg_apt():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-3G',
                  'method': 'CISD',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 0.8590563582, -0.0006569697, -0.2602066624],
     [ 0.0111874296,  0.9928980271, -0.0093611496],
     [-0.2658904906,  0.0111217598,  0.5838446052],
     [ 0.863623574 , -0.0031184908, -0.2496915299],
     [-0.0149767984,  0.9998080264, -0.0209919416],
     [-0.2688165228,  0.0133362775,  0.5859017849],
     [ 0.8636235744, -0.0031184909,  0.2496915323],
     [-0.0149767991,  0.9998080262,  0.0209919432],
     [ 0.2688165228, -0.0133362775,  0.5859017851],
     [ 0.8590563579, -0.0006569696,  0.2602066616],
     [ 0.0111874311,  0.992898028 ,  0.009361148 ],
     [ 0.2658904911, -0.0111217599,  0.5838446048]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.000001, 0.000001, normalization='intermediate')
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

def test_cisd_vg_apt_full_norm():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-3G',
                  'method': 'CISD',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 0.8629684408, -0.0006387346, -0.2530131811],
     [ 0.0108769073,  0.993095152 , -0.0091067271],
     [-0.2585103382,  0.0108130602,  0.595342572 ],
     [ 0.8674088873, -0.0030319328, -0.2427293885],
     [-0.014561097 ,  0.9998133549, -0.0204121238],
     [-0.2613551544,  0.012966111 ,  0.5974486369],
     [ 0.8674088877, -0.003031933 ,  0.2427293908],
     [-0.0145610976,  0.9998133547,  0.0204121253],
     [ 0.2613551543, -0.0129661109,  0.5974486371],
     [ 0.8629684405, -0.0006387345,  0.2530131803],
     [ 0.0108769087,  0.9930951529,  0.0091067255],
     [ 0.2585103387, -0.0108130603,  0.5953425717]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.000001, 0.000001)
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

@pytest.mark.skip(reason="Too slow.")
def test_mp2_SO_vg_apt():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-6G',
                  'method': 'MP2_SO',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 8.572396770530035e-01, -7.559430868258476e-04, -2.642168437697568e-01],
     [ 1.611207360840840e-02,  9.920446590886923e-01, -6.822165921978578e-03],
     [-2.700847435341381e-01,  1.226343131510618e-02,  5.812264686321112e-01],
     [ 8.646843766547287e-01, -3.168781106529372e-03, -2.486722511965976e-01],
     [-2.002206176996521e-02,  1.001210721896598e+00, -2.593981450432889e-02],
     [-2.719394507732442e-01,  1.494149156158541e-02,  5.861936044684426e-01],
     [ 8.646843766372080e-01, -3.168781103904152e-03,  2.486722512510167e-01],
     [-2.002206177920077e-02,  1.001210721897973e+00,  2.593981451158348e-02],
     [ 2.719394507761185e-01, -1.494149156400778e-02,  5.861936044403562e-01],
     [ 8.572396770305324e-01, -7.559430889218474e-04,  2.642168437336123e-01],
     [ 1.611207361557041e-02,  9.920446590869469e-01,  6.822165910867008e-03],
     [ 2.700847434544701e-01, -1.226343130344240e-02,  5.812264689891309e-01]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001, normalization='intermediate')
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

@pytest.mark.skip(reason="Too slow.")
def test_mp2_SO_vg_apt_full_norm():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-6G',
                  'method': 'MP2_SO',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 8.588933759284846e-01, -7.471864363987897e-04, -2.611572889862127e-01],
     [ 1.592543548965695e-02,  9.921368117126759e-01, -6.743315545857633e-03],
     [-2.669561513063203e-01,  1.212137487927043e-02,  5.860754089583907e-01],
     [ 8.662518380440263e-01, -3.132074760792831e-03, -2.457905426708449e-01],
     [-1.979013135378825e-02,  1.001196697205394e+00, -2.563943868650645e-02],
     [-2.687893740934226e-01,  1.476841316435276e-02,  5.909890559215814e-01],
     [ 8.662518380267086e-01, -3.132074758198009e-03,  2.457905427246329e-01],
     [-1.979013136291682e-02,  1.001196697206753e+00,  2.563943869367769e-02],
     [ 2.687893740962636e-01, -1.476841316674711e-02,  5.909890558938196e-01],
     [ 8.588933759062738e-01, -7.471864384705286e-04,  2.611572889504862e-01],
     [ 1.592543549673600e-02,  9.921368117109709e-01,  6.743315534874257e-03],
     [ 2.669561512275753e-01, -1.212137486774174e-02,  5.860754093112697e-01]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001)
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

@pytest.mark.skip(reason="Too slow.")
def test_cid_SO_vg_apt():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-6G',
                  'method': 'CID_SO',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Reference values to be computed when this test is unskipped.
    vg_apt_ref = np.zeros((12, 3))

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001, normalization='intermediate')
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

@pytest.mark.skip(reason="Too slow.")
def test_cid_SO_vg_apt_full_norm():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-6G',
                  'method': 'CID_SO',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Reference values to be computed when this test is unskipped.
    vg_apt_ref = np.zeros((12, 3))

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.0001, 0.0001)
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

@pytest.mark.skip(reason="Too slow.")
def test_cisd_SO_vg_apt():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-3G',
                  'method': 'CISD_SO',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 0.8590563582, -0.0006569697, -0.2602066624],
     [ 0.0111874296,  0.9928980271, -0.0093611496],
     [-0.2658904906,  0.0111217598,  0.5838446052],
     [ 0.863623574 , -0.0031184908, -0.2496915299],
     [-0.0149767984,  0.9998080264, -0.0209919416],
     [-0.2688165228,  0.0133362775,  0.5859017849],
     [ 0.8636235744, -0.0031184909,  0.2496915323],
     [-0.0149767991,  0.9998080262,  0.0209919432],
     [ 0.2688165228, -0.0133362775,  0.5859017851],
     [ 0.8590563579, -0.0006569696,  0.2602066616],
     [ 0.0111874311,  0.992898028 ,  0.009361148 ],
     [ 0.2658904911, -0.0111217599,  0.5838446048]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.000001, 0.000001, normalization='intermediate')
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)

@pytest.mark.skip(reason="Too slow.")
def test_cisd_SO_vg_apt_full_norm():
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-3G',
                  'method': 'CISD_SO',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'F_mom': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    vg_apt_ref = np.array(
    [[ 0.8629684408, -0.0006387346, -0.2530131811],
     [ 0.0108769073,  0.993095152 , -0.0091067271],
     [-0.2585103382,  0.0108130602,  0.595342572 ],
     [ 0.8674088873, -0.0030319328, -0.2427293885],
     [-0.014561097 ,  0.9998133549, -0.0204121238],
     [-0.2613551544,  0.012966111 ,  0.5974486369],
     [ 0.8674088877, -0.003031933 ,  0.2427293908],
     [-0.0145610976,  0.9998133547,  0.0204121253],
     [ 0.2613551543, -0.0129661109,  0.5974486371],
     [ 0.8629684405, -0.0006387345,  0.2530131803],
     [ 0.0108769087,  0.9930951529,  0.0091067255],
     [ 0.2585103387, -0.0108130603,  0.5953425717]])

    P_electronic, P_nuclear = apyib.parallel.compute_parallel_tensor(parameters, apyib.perturbations.VECTOR_POTENTIAL, 0.000001, 0.000001)
    P = P_electronic + P_nuclear

    assert(np.max(np.abs(P - vg_apt_ref)) < 1e-7)
