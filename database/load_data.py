import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = PROJECT_ROOT / "data" / "structured"
DATABASE_PATH = Path(__file__).resolve().parent / "customer_support.db"
CSV_TABLES = {
	"customers.csv": "customers",
	"accounts.csv": "accounts",
	"products.csv": "products",
	"entitlements.csv": "entitlements",
	"support_agents.csv": "support_agents",
	"support_tickets.csv": "support_tickets",
	"ticket_events.csv": "ticket_events",
}


def load_csv_to_sqlite(
	csv_path: str | Path,
	table_name: str,
	connection: sqlite3.Connection,
) -> int | None:
	csv_path = Path(csv_path)
	if not csv_path.is_file():
		print(f"Missing source file: {csv_path}")
		return None

	dataframe = pd.read_csv(csv_path)
	dataframe.to_sql(table_name, connection, if_exists="replace", index=False)
	row_count = len(dataframe)
	print(f"Loaded {row_count} rows from {csv_path.name} into table '{table_name}'.")
	return row_count


def main() -> None:
	DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
	connection = sqlite3.connect(DATABASE_PATH)
	loaded_tables = []
	missing_files = []

	try:
		for csv_name, table_name in CSV_TABLES.items():
			csv_path = SOURCE_DIRECTORY / csv_name
			row_count = load_csv_to_sqlite(csv_path, table_name, connection)
			if row_count is None:
				missing_files.append(csv_name)
			else:
				loaded_tables.append(table_name)
	finally:
		connection.close()

	print("\nDatabase created successfully.")
	print("Tables loaded:")
	for table_name in loaded_tables:
		print(f"- {table_name}")

	if missing_files:
		print("Missing source files:")
		for csv_name in missing_files:
			print(f"- {csv_name}")


if __name__ == "__main__":
	main()
