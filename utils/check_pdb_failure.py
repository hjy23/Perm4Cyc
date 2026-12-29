import os
import pandas as pd
import hashlib
import base64
from rdkit import Chem
from rdkit.Chem import AllChem, SDWriter, MolToMolFile, MolToPDBFile, rdDistGeom


# 输入与输出路径
csv_file = '../../data/CycPeptMPDB_Peptide_Assay_PAMPA_processed.csv'
output_dir = '../../data/conformation_2'

# 读取 SMILES 列
df = pd.read_csv(csv_file)
smiles_list = df['SMILES'].dropna().unique()


def hash_smiles(smiles: str) -> str:
    sha = hashlib.sha256(smiles.encode()).digest()
    return base64.urlsafe_b64encode(sha).decode('utf-8')[:64]


def smiles_to_3d_mol(smiles, num_conformers=50, max_iterations=1000, random_seed=42, idx=0):
    """
    生成环肽的最低能量构象
    参数:
        smiles: 环肽的SMILES字符串
        num_conformers: 初始生成的构象数量
        max_iterations: 每个构象的最大尝试次数
        random_seed: 随机种子
    返回:
        RDKit Mol对象(包含最低能量构象) 或 None(失败时)
    """
    # 1. 从SMILES创建分子并添加氢原子
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print("错误: 无效的SMILES字符串")
        return None

    mol = Chem.AddHs(mol)  # 添加氢原子

    # 2. 生成初始构象集合
    try:
        # 使用ETKDGv3参数(优化环状分子)
        params = rdDistGeom.ETKDGv3()
        params.randomSeed = random_seed
        params.maxIterations = max_iterations
        params.numThreads = 0  # 使用所有CPU核心
        params.useRandomCoords = True  # 对环状分子有帮助
        params.enforceChirality = True  # 强制保持手性

        # 生成构象
        cids = rdDistGeom.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params)

        if len(cids) == 0:
            print("错误: 无法生成初始构象. idx:{} Smiles: {}".format(idx, smiles))
            return None

        print(f"成功生成 {len(cids)} 个初始构象")

        # 3. 能量最小化并找到最低能量构象
        min_energy = float('inf')
        best_conf_id = -1

        # 尝试使用MMFF94力场
        mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant='MMFF94s')
        use_mmff = mmff_props is not None

        if use_mmff:
            print("使用MMFF94s力场进行能量最小化")
        else:
            print("使用UFF力场进行能量最小化 (MMFF94不可用)")

        for cid in cids:
            # 能量最小化
            if use_mmff:
                # MMFF94最小化
                ff = AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=cid)
                if ff:
                    ff.Minimize(maxIts=200)
                    energy = ff.CalcEnergy()
            else:
                # UFF最小化
                AllChem.UFFOptimizeMolecule(mol, confId=cid, maxIters=200)
                ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
                energy = ff.CalcEnergy() if ff else float('inf')

            # 更新最低能量构象
            if energy < min_energy:
                min_energy = energy
                best_conf_id = cid

        if best_conf_id == -1:
            print("错误: 无法找到有效构象")
            return None

        print(f"最低能量构象ID: {best_conf_id}, 能量: {min_energy:.2f} kcal/mol")

        # 4. 创建只包含最低能量构象的新分子
        best_mol = Chem.Mol(mol)
        best_mol.RemoveAllConformers()
        best_conf = mol.GetConformer(best_conf_id)
        best_mol.AddConformer(best_conf)

        return best_mol

    except Exception as e:
        print(f"错误: 构象生成失败: {str(e)}")
        return None


def save_3d_mol_all_formats(mol, basename="mol3d"):
    """
    保存为 .sdf, .mol, .pdb 三种格式。
    basename: 保存文件的前缀路径（不包含扩展名）
    """
    # .sdf
    sdf_writer = SDWriter(f"{basename}.sdf")
    sdf_writer.write(mol)
    sdf_writer.close()

    # .mol
    MolToMolFile(mol, f"{basename}.mol")

    # .pdb
    MolToPDBFile(mol, f"{basename}.pdb")


for idx, smiles in enumerate(smiles_list):
    file_name = hash_smiles(smiles)
    file_path = os.path.join(output_dir, file_name)
    # 先判断文件是否存在，避免重复生成
    if os.path.exists(file_path + '.pdb'):
        # print(f"[跳过] 文件已存在: {file_path}.sdf")
        continue
    else:
        print(f"第 {idx + 1} 个分子pdb文件保存失败 {smiles}")

# nohup python -u check_pdb_failure.py > check_pdb_failure.log 2>&1 &
