"""Добавление молекулярных каркасов к таблицам CSV и XLSX."""

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


SCAFFOLD_COLUMNS = ["Canonical_SMILES", "Murcko_Scaffold", "Generic_Scaffold"]

def read_table(file_path, sep=";"):
    """Прочитать таблицу CSV или первый лист XLSX и вернуть DataFrame."""
    source_path = Path(file_path)
    extension = source_path.suffix.lower()
    if extension == ".csv":
        return pd.read_csv(source_path, sep=sep)
    if extension == ".xlsx":
        return pd.read_excel(source_path)
    raise ValueError("Поддерживаются только файлы .csv и .xlsx")


def _describe_structure(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None, None, "invalid"
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None or not mol.GetNumAtoms():
            return None, None, None, "invalid"
    except Exception as error:
        print(f"Ошибка чтения SMILES {smiles!r}: {error}")
        return None, None, None, "invalid"

    # Выделяем обычный каркас и обобщаем его.
    try:
        canonical = Chem.MolToSmiles(mol)
        murcko = MurckoScaffold.GetScaffoldForMol(mol)
        if not murcko.GetNumAtoms():
            return canonical, None, None, "acyclic"
        generic = MurckoScaffold.MakeScaffoldGeneric(murcko)
        return canonical, Chem.MolToSmiles(murcko), Chem.MolToSmiles(generic), "valid"
    except Exception as error:
        print(f"Ошибка расчёта каркаса для SMILES {smiles!r}: {error}")
        return None, None, None, "failed"


def add_scaffolds(file_path, sep=";"):
    """Добавить столбцы каркасов и вернуть путь к файлу XLSX."""
    source_path = Path(file_path)
    extension = source_path.suffix.lower()
    source = read_table(file_path, sep=sep)

    smiles_column = next(
        (col for col in source.columns if str(col).lower() == "smiles"),
        None,
    )
    if smiles_column is None:
        raise ValueError("В таблице отсутствует столбец SMILES")

    output_path = source_path.with_name(f"{source_path.stem}_with_scaffolds.xlsx")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Итоговый файл уже существует: {output_path}")

    conflicts = [column for column in SCAFFOLD_COLUMNS if column in source.columns]
    if conflicts:
        raise ValueError("В исходной таблице уже есть столбцы: " + ", ".join(conflicts))

    # Рассчитываем каркасы для каждой строки и сохраняем исходную таблицу.
    descriptions = source[smiles_column].map(_describe_structure)
    scaffolds = pd.DataFrame(
        descriptions.tolist(),
        columns=SCAFFOLD_COLUMNS + ["Status"],
        index=source.index,
    )
    result = pd.concat([source, scaffolds[SCAFFOLD_COLUMNS]], axis=1)
    pd.testing.assert_frame_equal(source, result.iloc[:, :source.shape[1]])

    result.to_excel(output_path, index=False)

    # Результат обработки и статистика.
    statuses = scaffolds["Status"].value_counts()
    print(f"Исходный файл: {source_path}")
    print(f"Формат: {extension.upper().lstrip('.')}")
    print(f"Исходных записей: {len(source)}")
    print(f"Итоговых записей: {len(result)}")
    print(f"Валидных SMILES: {len(source) - statuses.get('invalid', 0)}")
    print(f"Невалидных или пустых SMILES: {statuses.get('invalid', 0)}")
    print(f"Ациклических записей: {statuses.get('acyclic', 0)}")
    if statuses.get("failed", 0):
        print(f"Ошибок расчёта каркасов для валидных SMILES: {statuses.get('failed', 0)}")
    print(f"Уникальных канонических SMILES: {scaffolds['Canonical_SMILES'].nunique()}")
    print(f"Уникальных каркасов Бемиса — Мурко: {scaffolds['Murcko_Scaffold'].nunique()}")
    print(f"Уникальных обобщённых каркасов: {scaffolds['Generic_Scaffold'].nunique()}")
    print(f"Итоговый файл: {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Добавить молекулярные каркасы к таблице CSV или XLSX.")
    parser.add_argument("file_path", type=Path, help="Путь к исходному файлу")
    parser.add_argument("--sep", default=";", help="Разделитель CSV (по умолчанию ;).")
    arguments = parser.parse_args()
    try:
        add_scaffolds(arguments.file_path, sep=arguments.sep)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
