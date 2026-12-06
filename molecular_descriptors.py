"""Молекулярные дескрипторы, отпечатки и эмбеддинги для SMILES."""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from tqdm import tqdm


class MolecularDescriptors:
    """Рассчитывает признаки молекул без изменения входного столбца."""

    MOL2VEC_MODEL_PATH = Path(__file__).with_name("model_300dim.pkl")
    CHEMBERTA_MODEL = "DeepChem/ChemBERTa-77M-MLM"

    # Параметры отпечатков.
    FINGERPRINT_SIZE = 2048
    MORGAN_RADII = {"ECFP2": 1, "ECFP4": 2, "ECFP6": 3}
    MORGAN_COUNT_RADIUS = 2
    MOL2VEC_RADIUS = 1

    @staticmethod
    def _molecules(smiles):
        """Преобразует SMILES в молекулы RDKIT с учётом возможных проблем в данных."""
        for position, value in enumerate(smiles):
            if not isinstance(value, str) or not value.strip():
                continue
            try:
                mol = Chem.MolFromSmiles(value.strip())
            except (ValueError, RuntimeError):
                continue
            if mol is not None and mol.GetNumAtoms():
                yield position, mol

    @staticmethod
    def _frame(smiles, columns, values):
        """Формирует итоговый фрейм в формате pandas, нам первое место возвращает SMILES"""
        result = pd.DataFrame(values, index=smiles.index, columns=columns)
        result.insert(0, "SMILES", smiles)
        return result

    @staticmethod
    def _calculate(smiles, columns, calculate, name):
        """Универсальный метод для расчёта дескриптеров. """
        values = np.full((len(smiles), len(columns)), np.nan)
        with tqdm(smiles, desc=name, unit="молекул", leave=True, file=sys.stdout) as progress:
            for position, mol in MolecularDescriptors._molecules(progress):
                try:
                    vector = calculate(mol)
                except (ValueError, RuntimeError, ArithmeticError):
                    continue
                if vector is not None:
                    values[position] = vector
        return MolecularDescriptors._frame(smiles, columns, values)

    @staticmethod
    def _fingerprint(smiles, prefix, size, calculate, name):
        columns = [f"{prefix}_{i}" for i in range(size)]
        return MolecularDescriptors._calculate(smiles, columns, calculate, name)

    @staticmethod
    def rdkit_descriptors(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает стандартные двумерные дескрипторы RDKit."""
        columns = [name for name, _ in Descriptors.descList]

        def calculate(mol: Chem.Mol) -> list[float]:
            values = Descriptors.CalcMolDescriptors(mol, missingVal=np.nan)
            return [values[name] for name in columns]

        return MolecularDescriptors._calculate(smiles, columns, calculate, "RDKit 2D")

    @staticmethod
    def mordred_descriptors(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает все двумерные дескрипторы Mordred."""
        from mordred import Calculator, descriptors

        calculator = Calculator(descriptors, ignore_3D=True)
        columns = [str(descriptor) for descriptor in calculator.descriptors]

        def calculate(mol: Chem.Mol) -> np.ndarray:
            return pd.to_numeric(list(calculator(mol)), errors="coerce")

        return MolecularDescriptors._calculate(smiles, columns, calculate, "Mordred 2D")

    @staticmethod
    def _morgan(smiles, radius, prefix):
        size = MolecularDescriptors.FINGERPRINT_SIZE
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=size)
        return MolecularDescriptors._fingerprint(smiles, prefix, size, generator.GetFingerprintAsNumPy, f"Morgan {prefix}")

    @staticmethod
    def morgan_ecfp2(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает бинарный ECFP2 с радиусом 1."""
        return MolecularDescriptors._morgan(smiles, MolecularDescriptors.MORGAN_RADII["ECFP2"], "ECFP2")

    @staticmethod
    def morgan_ecfp4(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает бинарный ECFP4 с радиусом 2."""
        return MolecularDescriptors._morgan(smiles, MolecularDescriptors.MORGAN_RADII["ECFP4"], "ECFP4")

    @staticmethod
    def morgan_ecfp6(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает бинарный ECFP6 с радиусом 3."""
        return MolecularDescriptors._morgan(smiles, MolecularDescriptors.MORGAN_RADII["ECFP6"], "ECFP6")

    @staticmethod
    def maccs_keys(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает 167 ключей MACCS, включая служебный бит."""
        from rdkit.Chem import MACCSkeys

        return MolecularDescriptors._fingerprint(smiles, "MACCS", 167, MACCSkeys.GenMACCSKeys, "MACCS Keys")

    @staticmethod
    def rdkit_fingerprint(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает бинарный топологический отпечаток RDKit."""
        size = MolecularDescriptors.FINGERPRINT_SIZE
        generator = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=size)
        return MolecularDescriptors._fingerprint(smiles, "RDKFP", size, generator.GetFingerprintAsNumPy, "RDKit Fingerprint")

    @staticmethod
    def atom_pair_fingerprint(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает бинарный отпечаток атомных пар."""
        size = MolecularDescriptors.FINGERPRINT_SIZE
        generator = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=size)
        return MolecularDescriptors._fingerprint(smiles, "AtomPair", size, generator.GetFingerprintAsNumPy, "Atom Pair Fingerprint")

    @staticmethod
    def topological_torsion(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает бинарный отпечаток топологических торсий."""
        size = MolecularDescriptors.FINGERPRINT_SIZE
        generator = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=size)
        return MolecularDescriptors._fingerprint(smiles, "Torsion", size, generator.GetFingerprintAsNumPy, "Topological Torsion")

    @staticmethod
    def morgan_count(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает частоты фрагментов Morgan с радиусом 2."""
        size = MolecularDescriptors.FINGERPRINT_SIZE
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=MolecularDescriptors.MORGAN_COUNT_RADIUS, fpSize=size)

        return MolecularDescriptors._fingerprint(smiles, "MorganCount", size, generator.GetCountFingerprintAsNumPy, "Morgan Count")


    @staticmethod
    def chemberta_embeddings(smiles: pd.Series) -> pd.DataFrame:
        """Получает эмбеддинги предобученной модели ChemBERTa."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        model_id = MolecularDescriptors.CHEMBERTA_MODEL
        tqdm.write("ChemBERTa · загрузка модели и токенизатора", file=sys.stdout)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model, loading_info = AutoModel.from_pretrained(
            model_id, add_pooling_layer=False, output_loading_info=True,
        )
        values = np.full((len(smiles), model.config.hidden_size), np.nan, dtype=np.float32)
        if loading_info["missing_keys"]:
            raise RuntimeError("Не получилось загрузить веса: " +
                               ", ".join(loading_info["missing_keys"]))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        # У RoBERTa индексы позиций непустых токенов начинаются после pad_token_id.
        max_tokens = min(tokenizer.model_max_length,
                         model.config.max_position_embeddings - model.config.pad_token_id - 1)
        by_smiles = {}
        for position, _ in MolecularDescriptors._molecules(smiles):
            by_smiles.setdefault(smiles.iloc[position].strip(), []).append(position)

        texts = list(by_smiles)
        skipped = 0
        special_ids = torch.tensor(tokenizer.all_special_ids, device=device)
        with tqdm(total=len(smiles), desc="ChemBERTa", unit="молекул", leave=True, file=sys.stdout) as progress, torch.inference_mode():
            # Пустые и невалидные записи уже проверены при построении списка.
            progress.update(len(smiles) - sum(map(len, by_smiles.values())))
            for start in range(0, len(texts), 16):
                batch = texts[start:start + 16]
                encoded = tokenizer(batch, truncation=False, padding=False, verbose=False)
                accepted = [i for i, ids in enumerate(encoded["input_ids"]) if len(ids) <= max_tokens]
                skipped += sum(len(by_smiles[text]) for i, text in enumerate(batch) if i not in accepted)
                if accepted:
                    inputs = tokenizer.pad(
                        [{name: data[i] for name, data in encoded.items()} for i in accepted],
                        padding=True, return_tensors="pt",
                    ).to(device)
                    hidden = model(**inputs).last_hidden_state
                    mask = inputs["attention_mask"].bool() & ~torch.isin(inputs["input_ids"], special_ids)
                    counts = mask.sum(dim=1)
                    pooled = hidden.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1)
                    pooled = pooled / counts.clamp_min(1).unsqueeze(-1)
                    pooled[counts == 0] = torch.nan
                    vectors = pooled.float().cpu().numpy()
                    for index, vector in zip(accepted, vectors):
                        values[by_smiles[batch[index]]] = vector
                progress.update(sum(len(by_smiles[text]) for text in batch))
        if skipped:
            warnings.warn(
                f"ChemBERTa: строк с превышением лимита {max_tokens} токенов: {skipped}. "
                "Их эмбеддинги оставлены пустыми.", RuntimeWarning, stacklevel=2,
            )
        columns = [f"ChemBERTa_{i}" for i in range(values.shape[1])]
        return MolecularDescriptors._frame(smiles, columns, values)

    @staticmethod
    def mol2vec_embeddings(smiles: pd.Series) -> pd.DataFrame:
        """Рассчитывает ембединги Mol2vec."""
        from gensim.models import Word2Vec

        path = Path(MolecularDescriptors.MOL2VEC_MODEL_PATH).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"Веса Mol2vec не найдены: {path}. Скачайте model_300dim.pkl из "
                "https://github.com/samoturk/mol2vec/tree/master/examples/models "
                "и укажите путь в MolecularDescriptors.MOL2VEC_MODEL_PATH."
            )
        tqdm.write("Mol2vec · загрузка предобученных весов", file=sys.stdout)
        vectors = Word2Vec.load(str(path)).wv

        generator = rdFingerprintGenerator.GetMorganGenerator(radius=MolecularDescriptors.MOL2VEC_RADIUS)
        unknown = next((token for token in ("UNK", "<UNK>", "<unk>") if token in vectors), None)

        def calculate(mol: Chem.Mol) -> np.ndarray | None:
            info = rdFingerprintGenerator.AdditionalOutput()
            info.CollectBitInfoMap()
            generator.GetSparseCountFingerprint(mol, additionalOutput=info)
            # Сортировка по атому и радиусу воспроизводит последовательность Mol2vec.
            environments = sorted((atom, radius, str(identifier))
                                  for identifier, occurrences in info.GetBitInfoMap().items()
                                  for atom, radius in occurrences)
            tokens = [token if token in vectors else unknown for _, _, token in environments]
            known = [token for token in tokens if token is not None]
            if not known:
                return None
            return vectors[known].sum(axis=0)

        columns = [f"Mol2vec_{i}" for i in range(vectors.vector_size)]
        return MolecularDescriptors._calculate(smiles, columns, calculate, "Mol2vec")
