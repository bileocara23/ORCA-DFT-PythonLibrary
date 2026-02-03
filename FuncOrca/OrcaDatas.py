import numpy as np
import os, glob, re
from scipy.constants import Avogadro
from scipy.constants import physical_constants as p_c
import matplotlib.pyplot as plt
import pandas as pd

pesos_atomicos = {
    "H": 1.008, "C": 12.011, "O": 15.999, "N": 14.007,
    "Mo": 95.95, "Fe": 55.845, "Cl": 35.45, "Br": 79.904,
    "S": 32.065, "I": 126.904, "P": 30.974, "Si": 28.085,
    "Cu": 63.546, "Zn": 65.38, "Ag": 107.8682, "Au": 196.966569,
    "Pt": 195.084, "Pd": 106.42, "Rh": 102.90550, "Ru": 101.07,
    "Hg": 200.592, "Cd": 112.414, "Sn": 118.710, "Pb": 207.2,
    "As": 74.92160, "Se": 78.971, "Te": 127.60, "Sb": 121.760,
    "Bi": 208.98040, "Tl": 204.38, "In": 114.818, "Ga": 69.723,
    "Al": 26.9815385, "Mg": 24.305, "Ca": 40.078, "Na": 22.989769,
    "K": 39.0983, "Li": 6.94, "Ba": 137.327, "Sr": 87.62,
    "Cs": 132.90545196, "Rb": 85.4678, "Fr": 223, "Ra": 226,
    "Ac": 227, "Th": 232.0381, "Pa": 231.03588, "U": 238.02891,
    "Hf": 178.49, "Os": 190.23, "Y": 88.90585
}

def align_vector(v_from, v_to):
    """Cria uma matriz de rotação que alinha v_from com v_to"""
    v_from = v_from / np.linalg.norm(v_from)
    v_to = v_to / np.linalg.norm(v_to)
    v = np.cross(v_from, v_to)
    c = np.dot(v_from, v_to)
    if np.linalg.norm(v) == 0:
        return np.eye(3)  # já estão alinhados
    s = np.linalg.norm(v)
    kmat = np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])
    R = np.eye(3) + kmat + kmat @ kmat * ((1 - c) / (s ** 2))
    return R

def EnergyHL(archive):

    Orbital = []
    k = 0
    flag = 0
    cycle = SCFCycles(archive)
    print(archive)
    found = 0

    with open(archive, 'r') as arch:
        for line in arch:
            cut = line.split()
            
            #find converged cycle
            if 'SCF CONVERGED AFTER' in line and f'{cycle}' in line:
                found = 'found'

            #found converged cycle
            if found == 'found':
                #find start orbitals
                if "ORBITAL ENERGIES" in line:
                    flag = "primeiraparte"
                    continue
                
                #find final orbitals
                if "-----------------------" in cut or "*Only the first" in line:
                    flag = "segundaparte"
                    continue
                
                #append orbitals
                if flag == "primeiraparte":
                    if str(k) in cut:
                        Orbital.append(cut)
                        k+=1 #count orbital densities

    arch.close()

    Orbital = np.array(Orbital)

    return Orbital


def OptCycles(archive):

    cycle = 0

    with open(archive, "r") as arch2:
        for line2 in arch2:
            cut1 = line2.split()
            if "GEOMETRY OPTIMIZATION CYCLE" in ' '.join(cut1[1:4]):
                cycle = cut1[4]
    arch2.close()

    return cycle

def SCFCycles(archive):

    cycle = 0

    with open(archive, "r") as arch:
        for line in arch:
            cut1 = line.split()
            if "SCF CONVERGED AFTER" in line:
                cycle = cut1[4]
    arch.close()

    return cycle

def InitialPos(archive):

    Initial_pos = []
    flag = 0
    flag2 = 0
    with open(archive, "r") as arch:

        for line in arch:
            cut = line.split()

            #FIND START LINE OF MATRIX IN ORCA *.OUT
            if "INPUT FILE" in line:
                flag = "find"
                continue

            if "* xyz" in line:
                flag2 = 'find2'

            #FIND FINAL LINE OF MATRIX IN ORCA *.OUT
            if 'END OF INPUT' in line:
                flag = "end"
                continue

            #TO APPEND INITIAL POSITION OF ATOMS
            if flag == "find" and flag2 == 'find2':
                if '*' in line:
                    continue
                if len(cut) == 6: #FOR <100 ATOMS
                    Initial_pos.append(cut[2:])

                if len(cut) == 5: #FOR >=100 ATOMS
                    Initial_pos.append(cut[1:])
    arch.close()

    Initial_pos = np.array(Initial_pos)
    return Initial_pos


def FinalPos(archive):

    Final_pos = []
    flag = 0
    cycle = OptCycles(archive)

    with open(archive, "r") as arch:
        for line in arch:
            cut = line.split()
            if 'GEOMETRY OPTIMIZATION CYCLE' in line and cycle in line:
                flag = 'find'

            if "CARTESIAN COORDINATES (A.U.)" in line:
                flag = 'end'

            if flag == 'find':
                if len(cut) == 4:
                    Final_pos.append(cut)

    Final_pos = np.array(Final_pos)
    return Final_pos


def CompTime(archive):

    Total_time = []

    with open(archive) as arch:
        for line in arch:
            cut = line.split()

            if 'TOTAL RUN TIME' in line:
                Total_time.append(cut)
    
    arch.close()
    CompTime = np.array([['day', float(Total_time[0][3])],
                ['hours', float(Total_time[0][5])],
                ['minutes', float(Total_time[0][7])],
                ['seconds', float(Total_time[0][9])],
                ['msec', float(Total_time[0][11])]])

    return CompTime


def CatchOpt(archive, cycle):

    Final_pos = []
    flag = 0

    with open(archive, "r") as arch:

        for line in arch:
            cut = line.split()
            if 'GEOMETRY OPTIMIZATION CYCLE' in line and cycle in cut:
                flag = 'find'

            if "CARTESIAN COORDINATES (A.U.)" in line:
                flag = 'end'

            if flag == 'find':
                if len(cut) == 4:
                    Final_pos.append(cut)
    
    arch.close()

    Final_pos = np.array(Final_pos)
    return Final_pos


def HCharges(archive):

    charges = [['CHARGE', 'N ATOM', 'ATOM', 'CHARGE', 'SPIN']]
    inputcharge = 'unknow'
    TotalHirshfeld = 0
    countxyz = 0
    counthirshfeld = 0
    flag = 0

    with open(archive, 'r') as archcount:
        for line2 in archcount:
            cut1 = line2.split()
            if "HIRSHFELD ANALYSIS" in line2:
                TotalHirshfeld += 1
    archcount.close()
    if TotalHirshfeld >= 1:
        with open(archive, 'r') as arch:
            for line in arch:
                cut = line.split()

                if 'xyz' in line and countxyz == 0:
                    inputcharge = cut[4]
                    countxyz+=1

                if 'HIRSHFELD ANALYSIS' in line:
                    counthirshfeld +=1
                
                if counthirshfeld == TotalHirshfeld:
                    if "ATOM" in line:
                        flag = 'found'
                        continue
                
                if line.strip() == "":
                    flag = 'end'

                if flag == 'found':
                    charges.append(cut)

        arch.close()

        for matrixline in charges[1:]:
            matrixline.insert(0, inputcharge)
        
        charges = np.array(charges)
    return charges


def Fukui(dir):
#['-1', '0', '+1']

    cargas1 = 0
    cargas0 = 0
    cargas_1 = 0

    allarchives = glob.glob(os.path.join(dir, '*.out'))

    for i in allarchives:
        matrix = HCharges(i)

        if matrix[1][0] == '+1':
            cargas1 = matrix[1:, 3].astype(float)
        if matrix[1][0] == '-1':
            cargas_1 = matrix[1:, 3].astype(float)
        if matrix[1][0] == '0':
            cargas0 = matrix[1:, 3].astype(float)

    fmais_fzero = cargas1 - cargas0
    fzero_fmenos = cargas0 - cargas_1
    fmais_fmenos = fmais_fzero - fzero_fmenos
    

    return fmais_fzero, fzero_fmenos, fmais_fmenos


def FinalSP(archive):
    with open(archive, "r") as arch:
        for line in arch:
            cut = line.split()

            if "FINAL SINGLE POINT" in line:
                energySP = cut[-1]


    arch.close()
    return energySP


def constHa_eV(value):
    ha_to_ev = p_c['Hartree energy in eV'][0]
    ha_to_joule = p_c['Hartree energy'][0]
    joulemol = ha_to_joule * Avogadro

    value = np.array(value).astype(float)
    convert_value = []
    
    if isinstance(value, list):
        for i in value:
            convert_value.append(i*ha_to_ev)
            convert_value.append(i*joulemol)

    
    else:
        convert_value.append(value*ha_to_ev)
        convert_value.append(value*joulemol)


    return convert_value


def centralize(matrix):
    coords = matrix[:, 1:].astype(float)

    # Centraliza
    coords -= np.median(coords, axis=0)

    # Junta de volta com o símbolo do átomo
    result = np.concatenate((matrix[:, 0].reshape(-1, 1), coords.astype(str)), axis=1)
    return result


def Create(matrix, name):

    with open(name, 'a') as archive:
        #archive.write(str(matrix.shape[0]) +'\n\n')
        for line in matrix:
            archive.write(' '.join(line.tolist()) + '\n')
    
    return f'Archive addicted: {name}'


def xyz(archive):
    
    matrix = []

    with open(archive, 'r') as archive:

        for line in archive:
            cut = line.split()

            if len(cut) == 4 and len(cut[0]) in [1,2]:
                matrix.append(cut)
    
    matrix = np.array(matrix)
    
    return matrix


def CountAtoms(archive, atoms):

    Final = FinalPos(archive, atoms)
    atomsT = []

    for i in range(len(atoms)):
        k = 0
        for z in range(len(Final)):
            if Final[z][0] in atoms[i]:
                k += 1

        matrix = [atoms[i], k]
        atomsT.append(matrix)

    atomsT = np.array(atomsT)
    somaatoms = 0

    for w in atomsT[:, 1].astype(int):
        somaatoms += w

    atomsT = np.insert(atomsT, atomsT.shape[0], [['Total:', somaatoms]], axis=0)

    return atomsT


def tddft_excited_states(archive):

    cycle = OptCycles(archive)
    flagopt = 0
    flagline = 0
    tddftresults = []

    with open(archive, 'r') as arch:
        for line in arch:
            cut = line.split()
            if f'GEOMETRY OPTIMIZATION CYCLE' in line and cycle in line:
                flagopt = 1
            
            if f'TD-DFT/TDA EXCITED STATES (SINGLETS)' in line and flagopt == 1:
                flagline = 1
                continue

            if 'TD-DFT/TDA-EXCITATION SPECTRA' in line:
                flagopt, flagline = 0, 0
            
            if flagline == 1 and flagopt == 1:
                if 'STATE' in line:
                    tddftresults.append([str(cut[0]), str(cut[1]), str(cut[2]), str(cut[5]), str(cut[6]), str(cut[9]), str(cut[11])])
                    
                if 'c=' in line:
                    tddftresults.append(cut)

    tddftresults = np.array(tddftresults)

    return tddftresults


def tddft_Abs_spec(archive, option):

    cycle = OptCycles(archive)
    flagopt = 0
    flagoption1 = 0
    tddftresults = []

    with open(archive, 'r') as arch:
        for line in arch:
            cut = line.split()

            if f'GEOMETRY OPTIMIZATION CYCLE' in line and cycle in line:
                flagopt = 1
            
            #PART FOR "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS" / option 1
            if option == '1':
            
                if cut == [] and flagoption1 == 1:
                    flagoption1, flagopt = 0, 0
            
                if 'ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS' in line and flagopt == 1:
                    flagoption1 = 1
                    continue
            
                if flagopt == 1 and flagoption1 == 1:
                    if len(cut) == 8:
                        tddftresults.append(cut)
            

            #PART FOR "ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS" / option 2
            if option == '2':
                
                if cut == [] and flagoption1 == 1:
                    flagopt, flagoption1 = 0, 0

                if 'ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS' in line and flagopt == 1:
                    flagoption1 = 1
                    continue
                
                if flagopt == 1 and flagoption1 == 1:
                    if len(cut) == 8:
                        tddftresults.append(cut)

    tddftresults = np.array(tddftresults)

    return tddftresults


def config_savefig(datas, name_x, name_y, finalname):
    
    plt.xlabel(name_x, fontsize=16)  # incrase font size x
    plt.ylabel(name_y, fontsize=16)  # increase font size y

    # axes config
    plt.xlim(-1, len(datas)+1)
    plt.ylim(min(datas)-1, max(datas)+1)
    plt.tick_params(axis='both', labelsize=15)

    # additional config
    plt.grid(True)
    plt.legend()

    # save fig
    plt.savefig(finalname, format='png', dpi=300, bbox_inches='tight')
    return f'fig save as {finalname} in dir'


def structure_info(archive):

    matrix = InitialPos(archive)
    
    count = {}

    for line in matrix:
        termo = line[0]
        if termo in count:
            count[termo] += 1
        else:
            count[termo] = 1

    matrix_final = []
    total = 0

    for termo, quant in count.items():

        matrix_final.append([termo, quant])
        total += int(quant)
    matrix_final.append(['TOTAL:', total])

    matrix_final = np.array(matrix_final)

    return matrix_final


def CatchFreq(archive):

    freqs = []
    flag = 0

    with open(archive, "r") as arch:

        for line in arch:
            cut = line.split()
            if "IR SPECTRUM" in line:
                flag = 'find'
                continue
            
            if "Mode" in line:
                continue

            if "The" in line:
                flag = 'final'
                continue

            if flag == 'find':
                if len(cut) in [8, 9]:
                    freqs.append(cut[0:4])
    arch.close()
    freqsarray = np.array(freqs)
    return freqsarray


def DeltaHL(archive):

    orbitals = EnergyHL(archive)
    for i in range(orbitals.shape[0]):
        if float(orbitals[i, 1]) == float(0):
            HOMO = float(orbitals[i-1, 3])
            LUMO = float(orbitals[i, 3])
            break
        else:
            continue
    value = LUMO - HOMO
    return value


def formatar_dados(deltad1, freqs):
    # Convertendo pesos atômicos e coordenadas
    dados_geometria = np.array([[pesos_atomicos[e.split('-')[1]], float(c), float(k)] for e, c, k in deltad1]).flatten()
    # Convertendo frequências
    dados_freq = np.array(freqs).flatten()
    
    # Criando colunas
    colunas_geom = [f"{nome} {i+1}" for i in range(len(deltad1)) for nome in ["Peso Atômico", "CARGA", "dist"]]
    colunas_freq = [f"Modo {i//3 + 1} - {['Freq', 'Eps', 'Int'][i%3]}" for i in range(len(dados_freq))]
    
    return dados_geometria, dados_freq, colunas_geom, colunas_freq


def makecsv(out, atom):
    print(out)
    Deltagap = DeltaHL(out)
    cargas = HCharges(out)[1:, 3]
    Efinal = FinalSP(out)
    freq = CatchFreq(out)
    deltad = DeltaDist(out, atom)

    carga_coluna = cargas[:-1].reshape(-1, 1)
    pos_carga = np.hstack((deltad, carga_coluna))

    dados_geometria, dados_freq, colunas_geom, colunas_freq = formatar_dados(pos_carga, freq)

    dados_finais = np.concatenate(([out], dados_geometria, dados_freq, [Efinal, Deltagap]))
    colunas = ['arquivo'] + colunas_geom + colunas_freq + ["Energia Final", "DeltaHL"]

    return dados_finais, colunas


def DeltaDist(archive, atom):

    structure = centralize(FinalPos(archive))
    for atoms in structure:
        if atoms[0] in str(atom):
            target = atoms

    
    indice_atom = np.where(structure[:, 0] == atom)[0][0]
    structure_notatom = np.delete(structure, indice_atom, axis=0)

    names = structure_notatom[:, 0].reshape(-1, 1)
    names = f'{atom}-' + names[:]
            
    #calc distance
    structure_notatom = structure_notatom[:, 1:].astype(float)
    target = target[1:].astype(float)
    vars = []
    for i in structure_notatom:
        deltaD = target-i
        normalize = np.linalg.norm(deltaD)
        vars.append(normalize)

    final_mat = np.array(vars).reshape(-1, 1)
    join_mat = np.hstack((names, final_mat))

    return join_mat


def Find_bond(arquivo, atomo1, atomo2, tamanho_ligacao):
    tamanho_ligacao = float(tamanho_ligacao)
    # === Etapa 1: Extrair e centralizar estrutura ===
    try:
        estrutura = xyz(arquivo)
        estrutura = centralize(estrutura)
    except Exception as e:
        print(f"Erro ao extrair a estrutura: {e}")
        return

    # === Etapa 2: Encontrar posições dos dois átomos ligados ===
    p1 = p2 = None
    for i in range(len(estrutura)):
        if atomo2 in estrutura[i, 0]:
            p2 = estrutura[i, 1:].astype(float)

    for i in range(len(estrutura)):
        if atomo1 in estrutura[i, 0]:
            pos = estrutura[i, 1:].astype(float)
            if np.linalg.norm(pos - p2) < tamanho_ligacao:
                p1 = pos
                break

    if p1 is None or p2 is None:
        print(f"Não foi possível encontrar ligação entre {atomo1} e {atomo2}.")
        return

    # === Etapa 3: Verificar quem está ligado a p1 ===
    matriz_final = []
    for i in range(len(estrutura)):
        pos = estrutura[i, 1:].astype(float)
        if np.linalg.norm(pos - p1) < tamanho_ligacao:
            matriz_final.append(estrutura[i])

    # === Etapa 4: Mostrar os resultados ===
    matriz_final = np.array(matriz_final)
    return matriz_final


def Sn2(estrutura, estrutura2, atomo1, atomo2, tamanho_ligacao, distancia):
    modulos = Find_bond(estrutura, atomo1, atomo2, tamanho_ligacao)
    xyz1 = xyz(estrutura)
    xyz2 = xyz(estrutura2)

    vec_atomo1 = modulos[0, 1:].astype(float)
    vec_atomo2 = None
    for i in range(len(modulos)):
        if atomo2 in modulos[i, 0]:
            vec_atomo2 = modulos[i, 1:].astype(float)
            break
    if vec_atomo2 is None:
        raise ValueError(f"{atomo2} não encontrado em ligação com {atomo1}.")

    # direção oposta a atomo2
    vec_at1_at2 = vec_atomo2 - vec_atomo1
    dir_OH = -vec_at1_at2 / np.linalg.norm(vec_at1_at2)

    # posição base do novo grupo (atomo3) a uma certa distância
    vec_at3 = vec_atomo1 + dir_OH * distancia

    # alinhamento e rotação
    coords_original = xyz2[:, 1:].astype(float)
    atoms_original = xyz2[:, 0]

    # inverter: queremos H -> O
    coords_invertido = coords_original[::-1]
    atoms_invertido = atoms_original[::-1]

    R = align_vector(np.array([1.0, 0.0, 0.0]), dir_OH)
    OH_rotated = coords_invertido @ R.T
    matriz_final = OH_rotated + vec_at3

    # juntar dados
    matriz_final = np.array(matriz_final)
    atomo3_final = np.hstack((atoms_invertido.reshape(-1, 1), matriz_final))
    return xyz1, atomo3_final
    
    
def atomsxyz(archive):
    xyz1 = xyz(archive)
    xyz1 = xyz1[:, 0]
    
    final_atoms = list(set(i[0] for i in xyz1))
    return final_atoms


#####PARA A BIBLIOTECA QUANTUMESPRESSO
def pps_atoms(xyzarchive, path_pps, PPs_type):
    #catch pps
    pps = os.listdir(path_pps)
    filtred_pps = []
    try:
        for name in pps:
            if PPs_type in name:
                complete_path = os.path.join(path_pps, name)
                filtred_pps.append(complete_path)
    except FileNotFoundError:
        print(f'Nada encontrado no diretorio: {pps}')

    #catch atoms
    atoms = atomsxyz(xyzarchive)

    #join PPs <-> atoms
    pps_atoms = []
    for i in atoms:
        for j in filtred_pps:
            cut = re.split('[./_]', j)
            if i in cut[3] and len(cut[3]) == len(i):
                pps_atoms.append([i, j])
                break

    return pps_atoms










