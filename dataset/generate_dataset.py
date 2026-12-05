"""
Dataset Generation Script for Library Member Usage Groups
-------------------------------------------------------
Generates a synthetic dataset of 350 college library members with realistic
usage patterns across four numerical features:
- Books_Borrowed_Per_Month
- Visits_Per_Month
- Late_Returns
- E_Resource_Hours

Saves the generated dataset to dataset/library_members.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def create_library_dataset(random_seed=42):
    """Create a synthetic dataset of 350 library members with realistic usage patterns."""
    rng = np.random.default_rng(random_seed)

    # Group 1: Frequent Borrowers and Regular Visitors (110 members)
    n_frequent = 110
    g1_books = np.clip(rng.normal(10.0, 2.5, n_frequent).round(), 5, 18).astype(int)
    g1_visits = np.clip(rng.normal(14.0, 3.0, n_frequent).round(), 7, 24).astype(int)
    g1_late = np.clip(rng.normal(1.0, 0.9, n_frequent).round(), 0, 4).astype(int)
    g1_eresource = np.clip(rng.normal(6.5, 2.5, n_frequent), 1.0, 14.0).round(1)

    # Group 2: Digital Resource Users (110 members)
    n_digital = 110
    g2_books = np.clip(rng.normal(2.0, 1.2, n_digital).round(), 0, 5).astype(int)
    g2_visits = np.clip(rng.normal(4.0, 2.0, n_digital).round(), 0, 9).astype(int)
    g2_late = np.clip(rng.normal(0.4, 0.6, n_digital).round(), 0, 2).astype(int)
    g2_eresource = np.clip(rng.normal(22.0, 4.5, n_digital), 12.0, 35.0).round(1)

    # Group 3: Members with Frequent Late Returns (80 members)
    n_late_group = 80
    g3_books = np.clip(rng.normal(5.5, 1.8, n_late_group).round(), 2, 10).astype(int)
    g3_visits = np.clip(rng.normal(6.5, 2.2, n_late_group).round(), 2, 12).astype(int)
    g3_late = np.clip(rng.normal(4.5, 1.4, n_late_group).round(), 2, 9).astype(int)
    g3_eresource = np.clip(rng.normal(3.5, 1.8, n_late_group), 0.0, 9.0).round(1)

    # Group 4: Light / Occasional Users (50 members)
    n_light = 50
    g4_books = np.clip(rng.normal(1.5, 1.0, n_light).round(), 0, 4).astype(int)
    g4_visits = np.clip(rng.normal(2.5, 1.3, n_light).round(), 1, 6).astype(int)
    g4_late = np.clip(rng.normal(0.5, 0.7, n_light).round(), 0, 2).astype(int)
    g4_eresource = np.clip(rng.normal(2.0, 1.2, n_light), 0.0, 5.0).round(1)

    # Combine all groups into single arrays
    books = np.concatenate([g1_books, g2_books, g3_books, g4_books])
    visits = np.concatenate([g1_visits, g2_visits, g3_visits, g4_visits])
    late_returns = np.concatenate([g1_late, g2_late, g3_late, g4_late])
    e_resource_hours = np.concatenate([g1_eresource, g2_eresource, g3_eresource, g4_eresource])

    # Build DataFrame and shuffle rows so groups are mixed realistically
    df = pd.DataFrame({
        "Books_Borrowed_Per_Month": books,
        "Visits_Per_Month": visits,
        "Late_Returns": late_returns,
        "E_Resource_Hours": e_resource_hours,
    })
    df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Assign sequential Member_IDs (LIB001 to LIB350)
    member_ids = [f"LIB{i:03d}" for i in range(1, len(df) + 1)]
    df.insert(0, "Member_ID", member_ids)

    return df


def main():
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "dataset" / "library_members.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = create_library_dataset(random_seed=42)
    df.to_csv(output_path, index=False)

    print(f"Dataset generated successfully: {output_path}")
    print(f"Total records: {len(df)}")
    print("First 5 records:")
    print(df.head())


if __name__ == "__main__":
    main()
