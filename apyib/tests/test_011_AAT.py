import psi4
import numpy as np
import apyib
import pytest
from ..data.molecules import *

def test_rhf_aat():
    # Set parameters for the calculation.
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-6G',
                  'method': 'RHF',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Setting RHF reference AAT.
    aat_ref = np.array(
    [[ 0.00000000000000,    0.00000000000000,   -0.22630653868957],
     [-0.00000000000000,   -0.00000000000000,    0.00000000000000],
     [ 0.32961125700525,   -0.00000000000000,   -0.00000000000000],
     [-0.00000000000000,   -0.00000000000000,    0.05989549730400],
     [ 0.00000000000000,    0.00000000000000,   -0.13650378268362],
     [-0.22920257093325,    0.21587263338256,   -0.00000000000000],
     [-0.00000000000000,   -0.00000000000000,    0.05989549730400],
     [-0.00000000000000,   -0.00000000000000,    0.13650378268362],
     [-0.22920257093325,   -0.21587263338256,    0.00000000000000]])

    # Compute energy.
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    E_tot = E_list[0] + E_list[1] + E_list[2]
    print(E_tot)

    H = apyib.hamiltonian.Hamiltonian(parameters)
    wfn = apyib.hf_wfn.hf_wfn(H)

    # Compute finite difference AATs inputs.
    finite_difference = apyib.fin_diff.finite_difference(parameters, basis, C)
    nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T = finite_difference.compute_AAT(0.0001, 0.0001)

    # Compute finite difference AATs.
    AATs = apyib.aats.AAT(parameters, wfn, C, basis, T_list, nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T, 0.0001, 0.0001)
    aat = np.zeros((3 * H.molecule.natom(), 3), dtype=np.cdouble)
    for lambd_alpha in range(3 * H.molecule.natom()):
        for beta in range(3):
            aat[lambd_alpha][beta] = AATs.compute_spatial_aats(lambd_alpha, beta)

    print(aat)

    assert(np.max(np.abs(aat-aat_ref)) < 1e-7)


def test_mp2_aat():
    # Set parameters for the calculation.
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-6G',
                  'method': 'MP2',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Setting MP2 reference AAT.
    I_00_ref = np.array(
    [[-0.097856900360615, -0.024464664951138,  0.069232106541966],
     [ 0.024686227422983,  0.005879922586945, -0.003819266089423],
     [-0.209265694313652, -0.051803561259253,  0.093935959595289],
     [-0.088710310616063, -0.022263494739757,  0.060278744166398],
     [-0.016456264690831, -0.004056816513517,  0.020292183723423],
     [-0.215140025600313, -0.05317143139671 ,  0.089029423759874],
     [-0.088710310631667, -0.022263494743767, -0.060278744172876],
     [-0.016456264697269, -0.004056816515104, -0.020292184243793],
     [ 0.215140025582485,  0.053171431392279,  0.089029423753599],
     [-0.097856900385283, -0.02446466495731 , -0.069232106543105],
     [ 0.024686227444831,  0.005879922592439,  0.00381926608413 ],
     [ 0.209265694510914,  0.051803561307904,  0.093935959578609]])
    
    I_0D_ref = np.array(
    [[ 0.006808740805464,  0.001695403965524, -0.005130119220599],
     [-0.000871959182927, -0.00021540761311 , -0.000115195855897],
     [ 0.013071058381498,  0.003251728200012, -0.008080999183209],
     [ 0.006420223678521,  0.001599163975967, -0.004808528656272],
     [ 0.00097884078409 ,  0.00024339858343 , -0.00054627260451 ],
     [ 0.013187776617029,  0.003280199759361, -0.007966306041871],
     [ 0.006420223679836,  0.001599163976289,  0.004808528656924],
     [ 0.000978840784731,  0.0002433985836  ,  0.000546272620396],
     [-0.013187776615873, -0.003280199759082, -0.007966306041163],
     [ 0.006808740806848,  0.001695403965874,  0.005130119220869],
     [-0.000871959184344, -0.000215407613452,  0.000115195856348],
     [-0.013071058393264, -0.003251728202942, -0.008080999183206]])
    
    I_D0_ref = np.array(
    [[-0.006808740892117, -0.001695403973672,  0.005130119233505],
     [ 0.0008719591981  ,  0.000215407614326,  0.000115195854473],
     [-0.013071058531117, -0.003251728212792,  0.008080999226863],
     [-0.006420223760504, -0.001599163986204,  0.004808528668143],
     [-0.000978840803084, -0.000243398587652,  0.000546272606263],
     [-0.01318777676535 , -0.003280199772866,  0.007966306084481],
     [-0.006420223761249, -0.001599163986388, -0.004808528668831],
     [-0.000978840803297, -0.000243398587705, -0.000546272622777],
     [ 0.013187776763665,  0.003280199772445,  0.007966306084511],
     [-0.006808740893785, -0.001695403974086, -0.005130119232304],
     [ 0.000871959199832,  0.000215407614753, -0.000115195854557],
     [ 0.013071058542963,  0.003251728215738,  0.008080999227038]])
    
    I_DD_ref = np.array(
    [[ 0.000030731202513,  0.000025700510925, -0.000056151104364],
     [-0.000014926915508, -0.000001173748787, -0.000005567152441],
     [ 0.000200327181323,  0.000027280454078, -0.000071478160397],
     [ 0.000006267830815, -0.000012114425716,  0.000026462669104],
     [ 0.000055984628475, -0.00000823375262 , -0.000005967671436],
     [ 0.000036781365687,  0.000042606324025,  0.00004963055636 ],
     [ 0.000006267830783, -0.000012114425726, -0.000026462669094],
     [ 0.00005598462845 , -0.000008233752626,  0.000005967681539],
     [-0.00003678136564 , -0.000042606324015,  0.00004963055628 ],
     [ 0.000030731202553,  0.00002570051094 ,  0.000056151104244],
     [-0.000014926915547, -0.000001173748799,  0.000005567152414],
     [-0.000200327181475, -0.000027280454112, -0.000071478160437]])

    aat_ref = I_00_ref + I_D0_ref + I_0D_ref + I_DD_ref

    # Compute energy.
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    E_tot = E_list[0] + E_list[1] + E_list[2]
    print(E_tot)

    H = apyib.hamiltonian.Hamiltonian(parameters)
    wfn = apyib.hf_wfn.hf_wfn(H)

    # Compute finite difference AATs inputs.
    finite_difference = apyib.fin_diff.finite_difference(parameters, basis, C)
    nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T = finite_difference.compute_AAT(0.0001, 0.0001)

    # Compute finite difference AATs.
    AATs = apyib.aats.AAT(parameters, wfn, C, basis, T_list, nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T, 0.0001, 0.0001)
    aat = np.zeros((3 * H.molecule.natom(), 3), dtype=np.cdouble)
    for lambd_alpha in range(3 * H.molecule.natom()):
        for beta in range(3):
            aat[lambd_alpha][beta] = AATs.compute_spatial_aats(lambd_alpha, beta, normalization='intermediate')

    assert(np.max(np.abs(aat-aat_ref)) < 1e-7)

def test_mp2_aat_full_norm():
    # Set parameters for the calculation.
    parameters = {'geom': moldict["(H2)_2"],
                  'basis': 'STO-6G',
                  'method': 'MP2',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Setting fully normalized reference AAT.
    I_00_ref = np.array(
    [[-0.096723351176647, -0.024181272559026,  0.068430139624694],
     [ 0.02440026853828 ,  0.005811811081961, -0.00377502469012 ],
     [-0.206841614525112, -0.05120348217461 ,  0.092847829558901],
     [-0.087682713190163, -0.022005600141307,  0.059580490685184],
     [-0.016265639556674, -0.004009823395063,  0.02005712427525 ],
     [-0.212647898835307, -0.052555507198603,  0.087998129804366],
     [-0.087682713189233, -0.022005600140938, -0.059580490681089],
     [-0.016265639573135, -0.004009823398961, -0.02005712428386 ],
     [ 0.212647898839365,  0.052555507199591,  0.087998129794764],
     [-0.096723351213789, -0.024181272568481, -0.068430139622883],
     [ 0.024400268460648,  0.005811811062735,  0.003775024581204],
     [ 0.206841614521018,  0.051203482173443,  0.092847829566123]])

    I_0D_ref = np.array(
    [[ 0.006729870102103,  0.001675764841709, -0.005070693238922],
     [-0.000861858633735, -0.000212912387148, -0.000113861456894],
     [ 0.012919646614914,  0.003214061019705, -0.007987390964472],
     [ 0.006345853458475,  0.001580639671651, -0.004752827896155],
     [ 0.000967502144395,  0.000240579116881, -0.000539944722178],
     [ 0.013035012801975,  0.003242202768246, -0.00787402640068 ],
     [ 0.006345853458529,  0.001580639671666,  0.004752827895969],
     [ 0.000967502145657,  0.000240579117194,  0.000539944722927],
     [-0.013035012802303, -0.003242202768324, -0.007874026399958],
     [ 0.006729870104109,  0.001675764842218,  0.005070693238991],
     [-0.000861858628602, -0.000212912385862,  0.000113861470701],
     [-0.012919646614301, -0.003214061019542, -0.007987390965115]])

    I_D0_ref = np.array(
    [[-0.006729870187304, -0.001675764849652,  0.005070693251512],
     [ 0.000861858648603,  0.000212912388307,  0.000113861455361],
     [-0.012919646761546, -0.003214061032019,  0.007987391007058],
     [-0.006345853539045, -0.001580639681657,  0.004752827907825],
     [-0.000967502162469, -0.000240579120877,  0.000539944723795],
     [-0.013035012947752, -0.003242202781376,  0.007874026442289],
     [-0.006345853537955, -0.001580639681385, -0.004752827907489],
     [-0.000967502164103, -0.000240579121288, -0.000539944725327],
     [ 0.013035012947641,  0.00324220278135 ,  0.00787402644207 ],
     [-0.00672987018937 , -0.001675764850167, -0.005070693250025],
     [ 0.000861858644177,  0.000212912387211, -0.000113861468837],
     [ 0.012919646761641,  0.003214061032042,  0.007987391007655]])

    I_DD_ref = np.array(
    [[ 0.000030375220123,  0.000025402802803, -0.000055133014035],
     [-0.000014754005958, -0.000001160152387, -0.000005441973293],
     [ 0.000198006642816,  0.00002696444432 , -0.000069951395404],
     [ 0.000006195225855, -0.000011974095329,  0.000025758136646],
     [ 0.000055336116895, -0.000008138374957, -0.00000586253615 ],
     [ 0.000036355299728,  0.000042112783301,  0.000048356868496],
     [ 0.000006195225771, -0.000011974095351, -0.000025758136644],
     [ 0.000055336116907, -0.000008138374951,  0.000005862536224],
     [-0.0000363552997  , -0.000042112783298,  0.000048356868446],
     [ 0.000030375220166,  0.000025402802814,  0.000055133013892],
     [-0.000014754005978, -0.000001160152386,  0.000005441973575],
     [-0.000198006642872, -0.000026964444336, -0.000069951395413]])

    aat_ref = I_00_ref + I_D0_ref + I_0D_ref + I_DD_ref

    # Compute energy.
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    E_tot = E_list[0] + E_list[1] + E_list[2]
    print(E_tot)

    H = apyib.hamiltonian.Hamiltonian(parameters)
    wfn = apyib.hf_wfn.hf_wfn(H)

    # Compute finite difference AATs inputs.
    finite_difference = apyib.fin_diff.finite_difference(parameters, basis, C)
    nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T = finite_difference.compute_AAT(0.0001, 0.0001)

    # Compute finite difference AATs.
    AATs = apyib.aats.AAT(parameters, wfn, C, basis, T_list, nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T, 0.0001, 0.0001)
    aat = np.zeros((3 * H.molecule.natom(), 3), dtype=np.cdouble)
    for lambd_alpha in range(3 * H.molecule.natom()):
        for beta in range(3):
            aat[lambd_alpha][beta] = AATs.compute_spatial_aats(lambd_alpha, beta)

    assert(np.max(np.abs(aat-aat_ref)) < 1e-7)

def test_mp2_aat_fc():
    # Set parameters for the calculation.
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-6G',
                  'method': 'MP2',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': True,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Setting fully normalized reference AAT.
    I_00_ref = np.array(
    [[-0.000000000000885, -0.000000000000133, -0.221388055285698],
     [-0.000000000001037,  0.000000000001387,  0.000000000000555],
     [ 0.322447592891834, -0.000000000008758,  0.000000000000014],
     [ 0.000000000000298, -0.00000000000149 ,  0.058593758263478],
     [ 0.000000000003303, -0.00000000000104 , -0.133537080585562],
     [-0.224221200569403,  0.211180967869124, -0.000000000000488],
     [ 0.000000000000989,  0.000000000001123,  0.058593758265735],
     [-0.000000000001327, -0.000000000000625,  0.133537080582084],
     [-0.224221200546015, -0.211180967865547,  0.000000000000476]])

    I_0D_ref = np.array(
    [[ 0.000000000000018,  0.000000000000002,  0.006933445607431],
     [ 0.000000000000046, -0.000000000000018,  0.000000000000036],
     [-0.006425064384323,  0.000000000000112, -0.               ],
     [ 0.000000000000013,  0.000000000000019, -0.001737179355382],
     [-0.000000000000047,  0.000000000000013,  0.004157552320948],
     [ 0.004467813160596, -0.002705804054262, -0.000000000000001],
     [-0.000000000000038, -0.000000000000014, -0.001737179355417],
     [ 0.000000000000045,  0.000000000000008, -0.004157552320787],
     [ 0.004467813160123,  0.0027058040542  ,  0.000000000000001]])

    I_D0_ref = np.array(
    [[-0.000000000000023, -0.000000000000066, -0.006933445527731],
     [-0.000000000000015,  0.000000000000016,  0.000000000000018],
     [ 0.006425064333186, -0.000000000000106,  0.               ],
     [ 0.000000000000041,  0.000000000000015,  0.001737179409087],
     [ 0.000000000000071,  0.00000000000004 , -0.004157552391643],
     [-0.004467813570512,  0.002705804364734, -0.000000000000007],
     [-0.000000000000024,  0.000000000000067,  0.001737179409158],
     [-0.000000000000026, -0.000000000000048,  0.00415755239134 ],
     [-0.004467813569996, -0.002705804364666,  0.000000000000007]])

    I_DD_ref = np.array(
    [[ 0.000000000000033, -0.00000000000002 , -0.003120426021844],
     [-0.000000000000028,  0.000000000000035, -0.000000000000007],
     [ 0.013918781838518, -0.000000000000272,  0.               ],
     [-0.000000000000013, -0.000000000000053,  0.000463223383833],
     [ 0.000000000000033, -0.000000000000008, -0.003126854667737],
     [-0.008189297494473,  0.006450493269525,  0.000000000000003],
     [-0.000000000000056,  0.000000000000071,  0.000463223383812],
     [-0.000000000000012, -0.00000000000002 ,  0.003126854667669],
     [-0.008189297493953, -0.006450493269404, -0.000000000000003]])

    aat_ref = I_00_ref + I_D0_ref + I_0D_ref + I_DD_ref

    # Compute AATs in parallel.
    I = apyib.parallel.compute_parallel_aats(parameters, 0.0001, 0.0001)

    assert(np.max(np.abs(I-aat_ref)) < 1e-7)

@pytest.mark.skip(reason="Too slow.")
def test_cid_aat():
    # Set parameters for the calculation.
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-6G',
                  'method': 'CID',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Setting reference AAT.
    I_00_ref = np.array(
    [[ 0.000000000000615,  0.000000000000288, -0.226306484070573],
     [-0.000000000001284,  0.000000000002456,  0.000000000009745],
     [ 0.329611190264759, -0.000000000003012, -0.               ],
     [ 0.000000000000584, -0.000000000000022,  0.059895496710408],
     [ 0.000000000000922, -0.000000000000159, -0.136503781615856],
     [-0.229202569432311,  0.215872630800364,  0.000000000000086],
     [-0.000000000001647,  0.000000000001087,  0.05989549670396 ],
     [-0.000000000001775, -0.000000000000769,  0.136503781614182],
     [-0.229202569423767, -0.21587263080386 , -0.000000000000086]])

    I_0D_ref = np.array(
    [[-0.000000000000016, -0.000000000000004,  0.009719122239378],
     [-0.000000000000004, -0.00000000000003 , -0.000000000000007],
     [-0.008593312033004,  0.000000000000037, -0.               ],
     [-0.000000000000046,  0.               ,  0.001199562663158],
     [-0.000000000000058,  0.000000000000002,  0.00419309249157 ],
     [ 0.005975552929523, -0.002639002775059,  0.000000000000004],
     [ 0.000000000000074, -0.000000000000013,  0.001199562663249],
     [ 0.000000000000012,  0.000000000000009, -0.004193092491498],
     [ 0.005975552929327,  0.002639002775102, -0.000000000000004]])

    I_D0_ref = np.array(
    [[ 0.000000000000021, -0.000000000000008, -0.009719121979288],
     [ 0.000000000000077,  0.000000000000041,  0.000000000000138],
     [ 0.008593312029382, -0.000000000000037,  0.               ],
     [ 0.000000000000065,  0.000000000000007, -0.001199562713834],
     [ 0.000000000000082,  0.000000000000018, -0.004193092483275],
     [-0.005975553612676,  0.002639003322523, -0.000000000000003],
     [-0.000000000000075,  0.00000000000001 , -0.001199562713837],
     [ 0.000000000000094, -0.000000000000019,  0.004193092483204],
     [-0.005975553612565, -0.002639003322554,  0.000000000000003]])

    I_DD_ref = np.array(
    [[ 0.000000000000076,  0.000000000000007, -0.006571145180512],
     [ 0.000000000002677,  0.000000000001015, -0.000000000000175],
     [ 0.03605012126928 , -0.00000000000062 ,  0.000000000000001],
     [ 0.000000000000042, -0.000000000000022,  0.001267365504038],
     [ 0.000000000000008,  0.000000000000042, -0.009999089093697],
     [-0.020642645988524,  0.016765832724844, -0.000000000000034],
     [-0.000000000000056, -0.000000000000001,  0.001267365504546],
     [-0.000000000000143,  0.000000000000071,  0.009999089093786],
     [-0.020642645988882, -0.016765832725199,  0.000000000000003]])

    aat_ref = I_00_ref + I_D0_ref + I_0D_ref + I_DD_ref

    # Compute energy.
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    E_tot = E_list[0] + E_list[1] + E_list[2]
    print(E_tot)

    H = apyib.hamiltonian.Hamiltonian(parameters)
    wfn = apyib.hf_wfn.hf_wfn(H)

    # Compute finite difference AATs inputs.
    finite_difference = apyib.fin_diff.finite_difference(parameters, basis, C)
    nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T = finite_difference.compute_AAT(0.0001, 0.0001)

    # Compute finite difference AATs.
    AATs = apyib.aats.AAT(parameters, wfn, C, basis, T_list, nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T, 0.0001, 0.0001)
    aat = np.zeros((3 * H.molecule.natom(), 3), dtype=np.cdouble)
    for lambd_alpha in range(3 * H.molecule.natom()):
        for beta in range(3):
            aat[lambd_alpha][beta] = AATs.compute_spatial_aats(lambd_alpha, beta, normalization='intermediate')

    assert(np.max(np.abs(aat-aat_ref)) < 1e-7)

@pytest.mark.skip(reason="Too slow.")
def test_cid_aat_full_norm():
    # Set parameters for the calculation.
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-6G',
                  'method': 'CID',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Setting fully normalized reference AAT.
    I_00_ref = np.array(
    [[ 0.000000000001681, -0.000000000000066, -0.216369026352184],
     [ 0.000000000031349,  0.000000000013539,  0.000000000004924],
     [ 0.315137467648931, -0.000000000006571,  0.000000000000019],
     [ 0.000000000001682, -0.00000000000047 ,  0.057265395478773],
     [ 0.000000000001331,  0.000000000000033, -0.130509695508135],
     [-0.21913794022654 ,  0.206393339272046, -0.000000000000701],
     [-0.000000000000366, -0.000000000000273,  0.057265395481647],
     [-0.000000000000126,  0.00000000000079 ,  0.130509695509671],
     [-0.219137940232017, -0.206393339277598, -0.000000000000611]])

    I_0D_ref = np.array(
    [[-0.000000000000044,  0.000000000000001,  0.009292340979379],
     [-0.000000000000829, -0.000000000000166,  0.000000000001179],
     [-0.008215966789908,  0.00000000000008 ,  0.               ],
     [-0.000000000000053,  0.000000000000006,  0.001146888064831],
     [-0.000000000000045, -0.               ,  0.00400896750085 ],
     [ 0.005713157422038, -0.002523120198581,  0.000000000000005],
     [ 0.000000000000019,  0.000000000000003,  0.001146888064285],
     [-0.000000000000007, -0.00000000000001 , -0.004008967500919],
     [ 0.005713157422109,  0.002523120198647, -0.000000000000005]])

    I_D0_ref = np.array(
    [[ 0.000000000000039, -0.000000000000023, -0.009292340730827],
     [ 0.00000000000088 ,  0.00000000000017 , -0.000000000001101],
     [ 0.00821596678659 , -0.000000000000105, -0.               ],
     [ 0.00000000000001 ,  0.000000000000015, -0.001146888112374],
     [ 0.000000000000005,  0.000000000000022, -0.004008967492092],
     [-0.005713158075148,  0.002523120721989, -0.000000000000004],
     [-0.000000000000055,  0.000000000000019, -0.001146888111887],
     [-0.000000000000021, -0.000000000000001,  0.004008967492141],
     [-0.005713158075265, -0.002523120722027,  0.000000000000004]])

    I_DD_ref = np.array(
    [[ 0.000000000000072,  0.000000000000007, -0.006282596323029],
     [ 0.000000000002559,  0.00000000000097 , -0.000000000000168],
     [ 0.034467106277752, -0.000000000000593,  0.000000000000001],
     [ 0.00000000000004 , -0.000000000000021,  0.001211713581405],
     [ 0.000000000000008,  0.00000000000004 , -0.009560014070841],
     [-0.019736196388032,  0.016029619821933, -0.000000000000033],
     [-0.000000000000054, -0.000000000000001,  0.001211713581891],
     [-0.000000000000137,  0.000000000000068,  0.009560014070926],
     [-0.019736196388375, -0.016029619822273,  0.000000000000003]])

    aat_ref = I_00_ref + I_D0_ref + I_0D_ref + I_DD_ref

    # Compute energy.
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    E_tot = E_list[0] + E_list[1] + E_list[2]
    print(E_tot)

    H = apyib.hamiltonian.Hamiltonian(parameters)
    wfn = apyib.hf_wfn.hf_wfn(H)

    # Compute finite difference AATs inputs.
    finite_difference = apyib.fin_diff.finite_difference(parameters, basis, C)
    nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T = finite_difference.compute_AAT(0.0001, 0.0001)

    # Compute finite difference AATs.
    AATs = apyib.aats.AAT(parameters, wfn, C, basis, T_list, nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T, 0.0001, 0.0001)
    aat = np.zeros((3 * H.molecule.natom(), 3), dtype=np.cdouble)
    for lambd_alpha in range(3 * H.molecule.natom()):
        for beta in range(3):
            aat[lambd_alpha][beta] = AATs.compute_spatial_aats(lambd_alpha, beta)

    assert(np.max(np.abs(aat-aat_ref)) < 1e-7)

def test_cid_aat_fc():
    # Set parameters for the calculation.
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-6G',
                  'method': 'CID',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': True,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120}

    # Setting fully normalized reference AAT.
    I_00_ref = np.array(
    [[-0.000000000000865, -0.00000000000013 , -0.216366014494262],
     [-0.000000000001013,  0.000000000001356,  0.000000000000542],
     [ 0.315133083699127, -0.000000000008559,  0.000000000000013],
     [ 0.000000000000291, -0.000000000001456,  0.057264597838427],
     [ 0.000000000003228, -0.000000000001017, -0.130507880750658],
     [-0.219134891764742,  0.206390468082444, -0.000000000000477],
     [ 0.000000000000967,  0.000000000001097,  0.057264597840633],
     [-0.000000000001297, -0.000000000000611,  0.130507880747258],
     [-0.219134891741894, -0.206390468078957,  0.000000000000465]])

    I_0D_ref = np.array(
    [[ 0.000000000000023,  0.000000000000002,  0.008711373870197],
     [ 0.00000000000006 , -0.000000000000017,  0.000000000000125],
     [-0.008224150533593,  0.000000000000105, -0.               ],
     [ 0.000000000000016,  0.000000000000018,  0.001145949219258],
     [-0.000000000000062,  0.000000000000012,  0.004016041319127],
     [ 0.005718848172509, -0.002534518326999, -0.000000000000001],
     [-0.000000000000049, -0.000000000000013,  0.001145949219013],
     [ 0.000000000000056,  0.000000000000008, -0.004016041319151],
     [ 0.005718848171899,  0.002534518326931,  0.000000000000001]])

    I_D0_ref = np.array(
    [[ 0.000000000000014, -0.000000000000037, -0.00871137362683 ],
     [-0.000000000000014,  0.000000000000018, -0.000000000000063],
     [ 0.008224150538242, -0.000000000000099,  0.               ],
     [ 0.000000000000019, -0.000000000000005, -0.001145949266879],
     [ 0.000000000000056,  0.000000000000017, -0.004016041310459],
     [-0.005718848825692,  0.002534518850514, -0.000000000000007],
     [-0.00000000000006 ,  0.000000000000045, -0.001145949266655],
     [-0.               , -0.000000000000025,  0.004016041310337],
     [-0.005718848825031, -0.002534518850439,  0.000000000000007]])

    I_DD_ref = np.array(
    [[ 0.000000000000067, -0.000000000000044, -0.006326297657552],
     [-0.000000000000004,  0.000000000000126,  0.000000000000002],
     [ 0.034475163791576, -0.000000000000737,  0.               ],
     [-0.000000000000097, -0.000000000000121,  0.001213393111575],
     [ 0.000000000000051, -0.000000000000021, -0.009560380543719],
     [-0.019735452963484,  0.01602643832959 ,  0.000000000000002],
     [-0.000000000000044,  0.000000000000161,  0.00121339311152 ],
     [-0.000000000000067, -0.000000000000036,  0.009560380543523],
     [-0.019735452961626, -0.016026438329409, -0.000000000000002]])

    aat_ref = I_00_ref + I_D0_ref + I_0D_ref + I_DD_ref

    # Compute AATs in parallel.
    I = apyib.parallel.compute_parallel_aats(parameters, 0.0001, 0.0001)

    assert(np.max(np.abs(I-aat_ref)) < 1e-7)



# ---------------------------------------------------------------------------------------------------------------------
# Biorthonormal (LU) routes.
#
# The LU factorization S = L U moves the bra/ket orbital overlap into the determinant coefficients. L and U are
# triangular, so each orbital only mixes with lower-numbered ones and a determinant can only lose excitation level: the
# singles-and-doubles expansion is closed under the transformation, and the overlap must come out exactly, not to
# finite-difference accuracy. The oracle for the conversion is therefore the brute-force sum over determinant pairs,
# sum_KL b_K k_L det S(K,L), and the oracle for the full AAT is the original determinant route on the same wavefunction.
# ---------------------------------------------------------------------------------------------------------------------

import copy
import itertools
import types
from apyib.utils import compute_so_overlap


def spatial_to_SO_amplitudes(T, n_active, nv):
    # Closed shell, spin orbitals ordered 1a, 1b, 2a, 2b, ...:
    # c_{ia,ja}^{aa,ba} = t_ijab - t_ijba, c_{ia,jb}^{aa,bb} = t_ijab, c_{ia}^{aa} = t_ia.
    T1 = 0 if np.ndim(T[1]) == 0 else np.kron(T[1], np.eye(2))
    same_spin = np.einsum('pr,qs->pqrs', np.eye(2), np.eye(2))
    swapped_spin = np.einsum('ps,qr->pqrs', np.eye(2), np.eye(2))
    T2 = (np.einsum('ijab,IJAB->iIjJaAbB', T[2], same_spin) - np.einsum('ijba,IJAB->iIjJaAbB', T[2], swapped_spin))
    return [T[0], T1, T2.reshape(2 * n_active, 2 * n_active, 2 * nv, 2 * nv)]


def brute_force_SO_overlap(S, bra, ket, n_frozen, n_occ):
    # sum_KL b_K k_L det S(K,L) over the reference, singles and doubles. A determinant replaces occupied orbital i by
    # virtual a in place (and j by b), the convention of compute_SO_det. Amplitude rows start at the first active orbital.
    n_total = S.shape[0]
    occupied, virtual = range(n_frozen, n_occ), range(n_occ, n_total)

    def determinants(T):
        dets = [(list(range(n_occ)), T[0])]
        if np.ndim(T[1]) != 0:
            for i, a in itertools.product(occupied, virtual):
                orbitals = list(range(n_occ)); orbitals[i] = a
                dets.append((orbitals, T[1][i - n_frozen, a - n_occ]))
        for i, j in itertools.combinations(occupied, 2):
            for a, b in itertools.combinations(virtual, 2):
                orbitals = list(range(n_occ)); orbitals[i] = a; orbitals[j] = b
                dets.append((orbitals, T[2][i - n_frozen, j - n_frozen, a - n_occ, b - n_occ]))
        return dets

    return sum(b * k * np.linalg.det(S[np.ix_(K, L)]) for K, b in determinants(bra) for L, k in determinants(ket))


def random_closed_shell_amplitudes(rng, n_active, nv, singles):
    complex_random = lambda *shape: rng.normal(size=shape) + 1j * rng.normal(size=shape)
    T2 = complex_random(n_active, n_active, nv, nv)
    T2 = T2 + T2.transpose(1, 0, 3, 2)   # t_ijab = t_jiba
    return [complex(complex_random(1)[0]), complex_random(n_active, nv) if singles else 0, T2]


# (occupied, virtual, frozen) spatial orbitals; small enough for the brute-force sum.
_conversion_sizes = [(1, 1, 0), (2, 2, 0), (3, 2, 0), (3, 3, 1), (4, 2, 2)]


@pytest.mark.parametrize('singles', [True, False], ids=['CISD', 'doubles only'])
def test_lu_conversion_identity_overlap(singles):
    # With S = 1 the factors are L = U = 1, so both conversions must return the coefficients unchanged.
    rng = np.random.default_rng(7)
    n_occ, nv, n_frozen = 3, 2, 1
    n_total = n_occ + nv
    bra = random_closed_shell_amplitudes(rng, n_occ - n_frozen, nv, singles)
    ket = random_closed_shell_amplitudes(rng, n_occ - n_frozen, nv, singles)
    spatial = types.SimpleNamespace(nfzc=n_frozen, ndocc=n_occ, nbf=n_total, parameters={'method': 'CISD' if singles else 'CID'})
    spin_orbital = types.SimpleNamespace(nfzc=n_frozen, ndocc=n_occ, nbf=n_total)

    bra_spatial, ket_spatial = apyib.aats.AAT.convert_spatial_coefficients(spatial, np.eye(n_total), bra, ket)
    bra_SO_in = spatial_to_SO_amplitudes(bra, n_occ - n_frozen, nv)
    ket_SO_in = spatial_to_SO_amplitudes(ket, n_occ - n_frozen, nv)
    bra_SO, ket_SO = apyib.aats.AAT.convert_SO_coefficients(spin_orbital, np.eye(2 * n_total), bra_SO_in, ket_SO_in)

    for converted, original in [(bra_spatial, bra), (ket_spatial, ket), (bra_SO, bra_SO_in), (ket_SO, ket_SO_in)]:
        for x in range(3):
            assert np.max(np.abs(converted[x] - original[x])) < 1e-14


@pytest.mark.parametrize('n_occ, nv, n_frozen', _conversion_sizes)
def test_lu_conversion_matches_brute_force_overlap(n_occ, nv, n_frozen):
    # Random complex overlap and amplitudes (complex so a missing conjugation or a bra/ket transposition cannot hide).
    # The spin-orbital conversion must reproduce the brute-force overlap, and the spatial conversion must rebuild the
    # spin-orbital coefficients elementwise (Eq. SA_LU: the SO factors are the spatial ones on each spin block).
    rng = np.random.default_rng(10 * n_occ + nv + 100 * n_frozen)
    n_total, n_active = n_occ + nv, n_occ - n_frozen
    S = np.eye(n_total) + 0.15 * (rng.normal(size=(n_total, n_total)) + 1j * rng.normal(size=(n_total, n_total)))
    S_SO = np.kron(S, np.eye(2))
    bra = random_closed_shell_amplitudes(rng, n_active, nv, True)
    ket = random_closed_shell_amplitudes(rng, n_active, nv, True)
    bra_SO_in, ket_SO_in = spatial_to_SO_amplitudes(bra, n_active, nv), spatial_to_SO_amplitudes(ket, n_active, nv)

    spatial = types.SimpleNamespace(nfzc=n_frozen, ndocc=n_occ, nbf=n_total, parameters={'method': 'CISD'})
    spin_orbital = types.SimpleNamespace(nfzc=n_frozen, ndocc=n_occ, nbf=n_total)
    bra_spatial, ket_spatial = apyib.aats.AAT.convert_spatial_coefficients(spatial, S, bra, ket)
    bra_SO, ket_SO = apyib.aats.AAT.convert_SO_coefficients(spin_orbital, S_SO, bra_SO_in, ket_SO_in)

    reference = brute_force_SO_overlap(S_SO, bra_SO_in, ket_SO_in, 2 * n_frozen, 2 * n_occ)
    overlap_SO = bra_SO[0] * ket_SO[0] + np.sum(bra_SO[1] * ket_SO[1]) + 0.25 * np.sum(bra_SO[2] * ket_SO[2])
    overlap_spatial = (bra_spatial[0] * ket_spatial[0] + 2 * np.sum(bra_spatial[1] * ket_spatial[1])
                       + apyib.aats.AAT.contract_spatial_doubles(spatial, bra_spatial[2], ket_spatial[2]))
    assert abs(overlap_SO - reference) < 1e-12 * abs(reference)
    assert abs(overlap_spatial - reference) < 1e-12 * abs(reference)

    for converted_spatial, converted_SO in [(bra_spatial, bra_SO), (ket_spatial, ket_SO)]:
        rebuilt = spatial_to_SO_amplitudes(converted_spatial, n_active, nv)
        for x in range(3):
            assert np.max(np.abs(rebuilt[x] - converted_SO[x])) < 1e-12


@pytest.mark.parametrize('n_occ, nv, n_frozen', _conversion_sizes)
def test_lu_conversion_RHF_gives_occupied_determinant(n_occ, nv, n_frozen):
    # A single determinant has coefficient 1 and no singles or doubles, and the overlap of two determinants is the
    # determinant of their occupied block. In spin orbitals that block holds both spins, so it equals (det S_occ)^2 for
    # the spatial block S_occ. Both conversions must carry exactly that in the reference coefficients.
    rng = np.random.default_rng(1000 + 10 * n_occ + nv + 100 * n_frozen)
    n_total = n_occ + nv
    S = np.eye(n_total) + 0.15 * (rng.normal(size=(n_total, n_total)) + 1j * rng.normal(size=(n_total, n_total)))
    reference_only = [1, 0, 0]

    spatial = types.SimpleNamespace(nfzc=n_frozen, ndocc=n_occ, nbf=n_total, parameters={'method': 'RHF'})
    spin_orbital = types.SimpleNamespace(nfzc=n_frozen, ndocc=n_occ, nbf=n_total)
    bra_spatial, ket_spatial = apyib.aats.AAT.convert_spatial_coefficients(spatial, S, reference_only, reference_only)
    bra_SO, ket_SO = apyib.aats.AAT.convert_SO_coefficients(spin_orbital, np.kron(S, np.eye(2)), reference_only, reference_only)

    det_occupied_SO = np.linalg.det(np.kron(S, np.eye(2))[:2 * n_occ, :2 * n_occ])
    det_occupied_spatial = np.linalg.det(S[:n_occ, :n_occ])
    assert abs(det_occupied_SO - det_occupied_spatial**2) < 1e-13
    assert abs(bra_SO[0] * ket_SO[0] - det_occupied_SO) < 1e-13
    assert abs(bra_spatial[0] * ket_spatial[0] - det_occupied_SO) < 1e-13
    for converted in [bra_spatial, ket_spatial, bra_SO, ket_SO]:
        assert np.max(np.abs(converted[1])) == 0 and np.max(np.abs(converted[2])) == 0


def test_spin_orbital_overlap():
    # Spatial overlaps are written in spin orbitals (1a, 1b, 2a, 2b, ...) only for RHF; spin-orbital overlaps pass
    # through; a correlated spatial method raises, since its amplitudes are spatial.
    S = np.array([[1.0, 0.2], [0.3, 0.9]])
    S_SO = np.array([[1.0, 0.0, 0.2, 0.0],
                     [0.0, 1.0, 0.0, 0.2],
                     [0.3, 0.0, 0.9, 0.0],
                     [0.0, 0.3, 0.0, 0.9]])
    RHF = types.SimpleNamespace(nbf=2, parameters={'method': 'RHF'})
    assert np.array_equal(apyib.aats.AAT.spin_orbital_overlap(RHF, S), S_SO)
    CISD_SO = types.SimpleNamespace(nbf=2, parameters={'method': 'CISD_SO'})
    assert apyib.aats.AAT.spin_orbital_overlap(CISD_SO, S_SO) is S_SO
    CISD = types.SimpleNamespace(nbf=2, parameters={'method': 'CISD'})
    with pytest.raises(ValueError):
        apyib.aats.AAT.spin_orbital_overlap(CISD, S)


def _AAT_object(geom, method, freeze_core):
    parameters = {'geom': geom,
                  'basis': 'STO-3G',
                  'method': method,
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': freeze_core,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120}
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    H = apyib.hamiltonian.Hamiltonian(parameters)
    wfn = apyib.hf_wfn.hf_wfn(H)
    finite_difference = apyib.fin_diff.finite_difference(parameters, basis, C)
    displaced = finite_difference.compute_AAT(0.0001, 0.0001)
    return apyib.aats.AAT(parameters, wfn, C, basis, T_list, *displaced, 0.0001, 0.0001), 3 * H.molecule.natom()


def _spin_orbital_copy(AATs):
    # The same displaced wavefunctions written in spin orbitals, so every route sees one wavefunction and the
    # comparison is exact rather than limited by how tightly two separate solves converged.
    SO = copy.copy(AATs)
    SO.parameters = dict(AATs.parameters, method=AATs.parameters['method'] + '_SO')
    n_active, nv = AATs.ndocc - AATs.nfzc, AATs.nbf - AATs.ndocc
    to_SO = lambda S: compute_so_overlap(AATs.nbf, S)
    SO.overlap_uu = to_SO(AATs.overlap_uu)
    for name in ['overlap_up', 'overlap_un', 'overlap_pu', 'overlap_nu']:
        setattr(SO, name, [to_SO(S) for S in getattr(AATs, name)])
    for name in ['overlap_pp', 'overlap_pn', 'overlap_np', 'overlap_nn']:
        setattr(SO, name, [[to_SO(S) for S in row] for row in getattr(AATs, name)])
    SO.unperturbed_T = spatial_to_SO_amplitudes(AATs.unperturbed_T, n_active, nv)
    for name in ['nuc_pos_T', 'nuc_neg_T', 'mag_pos_T', 'mag_neg_T']:
        setattr(SO, name, [spatial_to_SO_amplitudes(T, n_active, nv) for T in getattr(AATs, name)])
    return SO


def _tensor(AATs, route, n, normalization):
    return np.array([[np.real(getattr(AATs, route)(lambd_alpha, beta, normalization=normalization))
                      for beta in range(3)] for lambd_alpha in range(n)])


@pytest.mark.parametrize('freeze_core', [False, True], ids=['all electron', 'frozen core'])
@pytest.mark.parametrize('method', ['MP2', 'CID', 'CISD'])
def test_lu_aat_matches_determinant_route(method, freeze_core):
    # H2O/STO-3G: spatial LU and spin-orbital LU against the spatial determinant route, which is itself checked against
    # the analytic AATs. Both normalizations, every element.
    AATs, n = _AAT_object(moldict["H2O"], method, freeze_core)
    SO = _spin_orbital_copy(AATs)
    for normalization in ['intermediate', 'full']:
        aat_ref = _tensor(AATs, 'compute_spatial_aats', n, normalization)
        assert np.max(np.abs(aat_ref)) > 1e-2   # a vanishing tensor would make the comparison empty
        assert np.max(np.abs(_tensor(AATs, 'compute_spatial_aats_LU', n, normalization) - aat_ref)) < 1e-12
        assert np.max(np.abs(_tensor(SO, 'compute_SO_aats_LU', n, normalization) - aat_ref)) < 1e-12


def test_lu_aat_RHF_matches_determinant_routes():
    # H2O/STO-3G RHF: both LU routes against the spatial determinant route (itself checked against the analytic RHF
    # AATs), plus the spin-orbital determinant route, which is cheap for one determinant. RHF has no _SO method: the
    # spin-orbital routes take the spatial overlaps and write them in spin orbitals. compute_SO_aats rewrites the stored
    # overlaps in place, so it gets its own copy.
    AATs, n = _AAT_object(moldict["H2O"], 'RHF', False)
    aat_ref = _tensor(AATs, 'compute_spatial_aats', n, 'full')
    assert np.max(np.abs(aat_ref)) > 1e-2
    assert np.max(np.abs(_tensor(AATs, 'compute_spatial_aats_LU', n, 'full') - aat_ref)) < 1e-12
    assert np.max(np.abs(_tensor(AATs, 'compute_SO_aats_LU', n, 'full') - aat_ref)) < 1e-12
    assert np.max(np.abs(_tensor(copy.deepcopy(AATs), 'compute_SO_aats', n, 'full') - aat_ref)) < 1e-12


@pytest.mark.slow
@pytest.mark.parametrize('method', ['MP2', 'CID', 'CISD'])
def test_SO_lu_aat_matches_SO_determinant_route(method):
    # (H2)2 has no core and few orbitals, so the original spin-orbital determinant route is affordable on a handful of
    # elements (it loops over every pair of doubles, minutes per element otherwise): the spin-orbital LU route must
    # reproduce it on the same wavefunction. The elements are the four largest of the spatial tensor.
    AATs, n = _AAT_object(moldict["(H2)_2"], method, False)
    SO = _spin_orbital_copy(AATs)
    spatial = np.abs(_tensor(AATs, 'compute_spatial_aats', n, 'full'))
    elements = [np.unravel_index(k, spatial.shape) for k in np.argsort(spatial, axis=None)[::-1][:4]]
    for normalization in ['intermediate', 'full']:
        for lambd_alpha, beta in elements:
            aat_ref = SO.compute_SO_aats(lambd_alpha, beta, normalization=normalization)
            assert abs(aat_ref) > 1e-2
            assert abs(SO.compute_SO_aats_LU(lambd_alpha, beta, normalization=normalization) - aat_ref) < 1e-12
