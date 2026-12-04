import argparse
import os

import duckdb
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu


#Data source parquet files read directly from HF
DATA_DIR = "hf://datasets/mvaccargiu/gitskills/data"
ARTIFACTS = f"{DATA_DIR}/artifacts/*.parquet"
SIBLINGS = f"{DATA_DIR}/artifact_siblings/*.parquet"
OUT_DIR = "results"

#Columns of the artifacts table (one row per SKILL.md file)
COL_REPO = "repo_full_name"
COL_PATH = "path"
COL_HASH = "file_sha"
COL_PRIMARY = "dedup_primary"
COL_COMPOSITION = "composition_fetched"
COL_HAS_SCRIPTS = "has_scripts"
COL_NAME = "name"

#Columns of the artifact_siblings table (files stored next to each representative skill)
SIB_REPO = "repo_full_name"
SIB_ARTIFACT_PATH = "artifact_path"
SIB_FILE_PATH = "entry_name"
SIB_ENTRY_TYPE = "entry_type"

#"Widely copied" is top 1% of distinct contents (same threshold as RQ1)
TOP_PERCENT = 1.0
TOP_N_EXAMPLES = 10

#File extensions treated as executable scripts
EXEC_EXT = {
    "py": "Python", "sh": "Shell", "bash": "Shell", "zsh": "Shell",
    "js": "JS/TS", "mjs": "JS/TS", "cjs": "JS/TS", "ts": "JS/TS",
    "ps1": "PowerShell", "rb": "Ruby", "go": "Go", "pl": "Perl",
}

#Rare types grouped as "Other" in Figure 2
OTHER_TYPES = {"Go", "Ruby", "Perl"}

#Figure style
COLOR_MAIN = "#1F4E79"
COLOR_HIGHLIGHT = "#D9822B"
plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14})

#Prints the columns and a few rows of each table (run with --inspect)
def inspect(con):
    for name, glob in [("artifacts", ARTIFACTS), ("artifact_siblings", SIBLINGS)]:
        print(f"\n {name} ")
        print(con.sql(f"DESCRIBE SELECT * FROM read_parquet('{glob}')").df()[["column_name", "column_type"]])
        print(con.sql(f"SELECT * FROM read_parquet('{glob}') LIMIT 3").df().T)

#Cliff's delta (effect size for Mann-Whitney U)
def cliffs_delta_from_u(u, n1, n2):
    return 2 * u / (n1 * n2) - 1

#Interpretation of Cliff's delta (Romano et al. thresholds)
def delta_magnitude(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"

#Cramer's V (effect size for the chi-square test)
def cramers_v(chi2, table):
    n = table.values.sum()
    k = min(table.shape) - 1
    return (chi2 / (n * k)) ** 0.5

#Interpretation of Cramer's V (Cohen's threshold, depending on the table size)
def v_magnitude(v, table):
    k = min(table.shape) - 1
    small, medium, large = {1: (0.1, 0.3, 0.5), 2: (0.07, 0.21, 0.35)}.get(k, (0.06, 0.17, 0.29))
    return ("negligible" if v < small else "small" if v < medium
            else "medium" if v < large else "large")


def main(do_inspect):
    os.makedirs(OUT_DIR, exist_ok=True)
    con = duckdb.connect()
    if do_inspect:
        inspect(con)
        return
#PREPROCESSING STEPS
#PREPROCESSING STEP 1 : load the needed columns of all 3.8M SKILL.md files
    print("Reading the artifacts table")
    con.sql(f"""
        CREATE TABLE art AS
        SELECT {COL_REPO} AS repo, {COL_PATH} AS path, {COL_HASH} AS hash,
               {COL_PRIMARY} AS is_primary, {COL_COMPOSITION} AS comp_fetched,
               {COL_HAS_SCRIPTS} AS has_scripts, {COL_NAME} AS skill_name
        FROM read_parquet('{ARTIFACTS}')
    """)
    
#PREPROCESSING STEP 2 : number of copies = distinct repositories per content hash computed on all files (Several copies in the same repository count once)
    con.sql("""
        CREATE TABLE copies AS
        SELECT hash, COUNT(DISTINCT repo) AS n_copies
        FROM art
        GROUP BY hash
    """)

#PREPROCESSING STEP 3 : threshold for "widely copied" (top 1% of distinct contents)
    threshold = con.sql(
        f"SELECT quantile_disc(n_copies, {1 - TOP_PERCENT / 100}) FROM copies"
    ).fetchall()[0][0]
    threshold = max(threshold, 2)

#PREPROCESSING STEP 4 : keep one representative per distinct content (dedup_primary = 1) whose folder was collected (composition_fetched = 1), and assign its reuse level
    con.sql(f"""
        CREATE TABLE reps AS
        SELECT a.hash, a.repo, a.path, a.skill_name,
               COALESCE(a.has_scripts, 0) = 1 AS has_scripts, c.n_copies,
               CASE WHEN c.n_copies = 1 THEN '1. Unique'
                    WHEN c.n_copies < {threshold} THEN '2. Rarely copied'
                    ELSE '3. Widely copied' END AS reuse_level
        FROM art a
        JOIN copies c ON a.hash = c.hash
        WHERE a.is_primary = 1 AND a.comp_fetched = 1
        QUALIFY ROW_NUMBER() OVER (PARTITION BY a.hash ORDER BY a.repo) = 1
    """)
    n_primary = con.sql("SELECT COUNT(DISTINCT hash) FROM art WHERE is_primary = 1").fetchall()[0][0]

#Executable files : files next to each representative, classified by extension
    ext_cases = " ".join(f"WHEN '{e}' THEN '{t}'" for e, t in EXEC_EXT.items())
    con.sql(f"""
        CREATE TABLE exec_files AS
        SELECT r.hash,
               CASE lower(regexp_extract(s.{SIB_FILE_PATH}, '\\.([A-Za-z0-9]+)$', 1))
                    {ext_cases} ELSE NULL END AS exec_type
        FROM read_parquet('{SIBLINGS}') s
        JOIN reps r ON s.{SIB_REPO} = r.repo AND s.{SIB_ARTIFACT_PATH} = r.path
        WHERE s.{SIB_ENTRY_TYPE} = 'file'
    """)
    con.sql("DELETE FROM exec_files WHERE exec_type IS NULL")

#Number of executable files per skill, and number of skills per executable type
    reps = con.sql("""
        SELECT r.*, COALESCE(e.n_exec, 0) AS n_exec_files
        FROM reps r
        LEFT JOIN (SELECT hash, COUNT(*) AS n_exec FROM exec_files GROUP BY hash) e
        USING (hash)
    """).df()
    types = con.sql("""
        SELECT exec_type, COUNT(DISTINCT hash) AS n_skills
        FROM exec_files GROUP BY exec_type ORDER BY n_skills DESC
    """).df()

#Same count with rare types grouped as "Other" (for Figure.2)
    other_list = ", ".join(f"'{t}'" for t in OTHER_TYPES)
    types_fig = con.sql(f"""
        SELECT CASE WHEN exec_type IN ({other_list}) THEN 'Other' ELSE exec_type END AS exec_type,
               COUNT(DISTINCT hash) AS n_skills
        FROM exec_files GROUP BY 1 ORDER BY n_skills DESC
    """).df()

#Printed and saved in results
    lines = []
    p = lines.append
    n = len(reps)
    with_s = reps[reps.has_scripts]
    without_s = reps[~reps.has_scripts]
    prevalence = len(with_s) / n * 100
    p(f"Distinct skills (representatives): {n_primary:,}")
    p(f"Distinct skills analysed (folder collected): {n:,}")
    p(f"'Widely copied' threshold (top {TOP_PERCENT}%): >= {threshold} repositories\n")

    p(" Part 1: how often do skills bundle executables? ")
    p(f"Prevalence of has_scripts: {prevalence:.1f}% ({len(with_s):,} skills)")
    types["% of skills with scripts"] = (types.n_skills / len(with_s) * 100).round(1)
    types_fig["pct"] = types_fig.n_skills / len(with_s) * 100
    p("Breakdown by type (a skill can contain several types):\n" + types.to_string(index=False))
    q = with_s.n_exec_files.quantile([0.25, 0.5, 0.75])
    p(f"Executable files per skill (skills with scripts): "
      f"median {q[0.5]:.0f}, IQR [{q[0.25]:.0f}–{q[0.75]:.0f}]\n")

#Part 2 : are skills with scripts copied more ? (copy counts, Mann-Withney U)
    p(" Part 2: how widely are skills with scripts copied? ")
    for label, grp in [("With scripts", with_s), ("Without scripts", without_s)]:
        q = grp.n_copies.quantile([0.25, 0.5, 0.75])
        p(f"{label}: copies median {q[0.5]:.0f}, IQR [{q[0.25]:.0f}–{q[0.75]:.0f}], n={len(grp):,}")
    u, pval = mannwhitneyu(with_s.n_copies, without_s.n_copies, alternative="two-sided")
    d = cliffs_delta_from_u(u, len(with_s), len(without_s))
    p(f"Mann-Whitney U = {u:,.0f}, p = {pval:.2e}; Cliff's delta = {d:.3f} ({delta_magnitude(d)})")

#Share of skills copied in at least 2 repositories with and without scripts
    for label, grp in [("With scripts", with_s), ("Without scripts", without_s)]:
        p(f"{label}: {(grp.n_copies >= 2).mean() * 100:.1f}% copied in >= 2 repositories")
    ct2 = pd.crosstab(reps.has_scripts, reps.n_copies >= 2)
    chi2b, pval_b, _, _ = chi2_contingency(ct2)
    v2 = cramers_v(chi2b, ct2)
    p(f"Chi-square = {chi2b:,.1f}, p = {pval_b:.2e}; Cramér's V = {v2:.3f} ({v_magnitude(v2, ct2)})\n")

#Share of skills with scripts by reuse level (chi-square test)
    ct = pd.crosstab(reps.reuse_level, reps.has_scripts)
    chi2, pval2, dof, _ = chi2_contingency(ct)
    v = cramers_v(chi2, ct)
    share = (reps.groupby("reuse_level").has_scripts.mean() * 100).round(1)
    group_n = reps.reuse_level.value_counts().sort_index()
    p("% with scripts by reuse level:\n" + share.to_string())
    p(f"Chi-square = {chi2:,.1f}, df = {dof}, p = {pval2:.2e}; "
      f"Cramér's V = {v:.3f} ({v_magnitude(v, ct)})")

#Number of repositories containing at least one skill with scripts
    reach = con.sql("""
        SELECT COUNT(DISTINCT a.repo)
        FROM art a
        JOIN reps r ON a.hash = r.hash
        WHERE r.has_scripts
    """).fetchall()[0][0]
    n_repos = con.sql("SELECT COUNT(DISTINCT repo) FROM art").fetchall()[0][0]
    p(f"Repositories containing at least one skill with scripts: {reach:,} "
      f"of {n_repos:,} ({reach / n_repos:.1%})\n")
    
#Concrete examples : most copied skills with scripts
    top = con.sql(f"""
        SELECT COALESCE(NULLIF(r.skill_name, ''), r.path) AS skill,
               r.n_copies AS repositories,
               string_agg(DISTINCT e.exec_type, ', ' ORDER BY e.exec_type) AS script_types,
               r.repo || '/' || r.path AS example_location
        FROM reps r
        LEFT JOIN exec_files e USING (hash)
        WHERE r.has_scripts
        GROUP BY ALL
        ORDER BY repositories DESC
        LIMIT {TOP_N_EXAMPLES}
    """).df()
    p(f" Top {TOP_N_EXAMPLES} most copied skills with scripts ")
    p(top[["skill", "repositories", "script_types"]].to_string(index=False))
    top.to_csv(f"{OUT_DIR}/rq2_top_skills_with_scripts.csv", index=False)

#Save the report and the tables
    report = "\n".join(lines)
    print(report)
    open(f"{OUT_DIR}/rq2_results.txt", "w", encoding="utf-8").write(report)
    share.to_csv(f"{OUT_DIR}/rq2_scripts_by_reuse_level.csv")
    types.to_csv(f"{OUT_DIR}/rq2_executable_types.csv", index=False)

#Figure 1: share of skills with with with scripts by reuse level
    ranges = {
        "1. Unique": "Unique\n(1 repo)",
        "2. Rarely copied": f"Rarely copied\n(2–{threshold - 1} repos)",
        "3. Widely copied": f"Widely copied\n(≥{threshold} repos)",
    }
    labels = [f"{ranges[k]}\nn = {group_n[k]:,}" for k in share.index]
    colors = [COLOR_HIGHLIGHT if k.startswith("3") else COLOR_MAIN for k in share.index]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(labels, share.values, color=colors, width=0.6)
    for i, val in enumerate(share.values):
        ax.text(i, val + share.max() * 0.02, f"{val:.1f}%", ha="center", va="bottom",
                fontweight="bold", zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

#Reference line: share among all skills
    ax.axhline(prevalence, color="grey", linestyle="--", linewidth=1.5,
               label=f"All skills: {prevalence:.1f}%", zorder=0)
    ax.legend(loc="upper left", frameon=False, fontsize=12)
    ax.set_ylabel("% of skills bundling scripts")
    ax.set_title("Share of skills bundling executable scripts, by reuse level")
    ax.set_ylim(0, max(share.values) * 1.2)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    p_txt = "p < 0.001" if pval2 < 0.001 else f"p = {pval2:.3f}"
    fig.text(0.5, 0.01, f"χ² = {chi2:,.0f}, {p_txt}; Cramér's V = {v:.3f} ({v_magnitude(v, ct)})",
             ha="center", fontsize=11, color="grey")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{OUT_DIR}/fig1_scripts_by_reuse_level.png", dpi=200)

#Figure 2 : executable file types
    t = types_fig.sort_values("pct")
    colors = [COLOR_HIGHLIGHT if x == t.pct.max() else COLOR_MAIN for x in t.pct]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(t.exec_type, t.pct, color=colors, height=0.6)
    for i, val in enumerate(t.pct):
        ax.text(val + 0.8, i, f"{val:.1f}%", va="center")
    ax.set_xlabel("% of skills with scripts")
    ax.set_title("Executable file types bundled in skills")
    ax.set_xlim(0, t.pct.max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.01, f"A skill can bundle several types (total > 100%). "
             f"Other = {', '.join(sorted(OTHER_TYPES))}.", ha="center", fontsize=11, color="grey")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{OUT_DIR}/fig2_executable_types.png", dpi=200)

#Figure 3 : most copied skills with scripts (repeated names = distinct versions)
    tt = top.iloc[::-1].reset_index(drop=True)
    dup = tt.skill.duplicated(keep=False)
    colors = [COLOR_HIGHLIGHT if x else COLOR_MAIN for x in dup]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(range(len(tt)), tt.repositories, color=colors, height=0.65)
    ax.set_yticks(range(len(tt)), tt.skill)
    for i, row in tt.iterrows():
        ax.text(row.repositories + tt.repositories.max() * 0.01, i,
                f"{row.repositories:,}  ({row.script_types})", va="center", fontsize=12)
    ax.set_xlabel("Number of repositories containing an identical copy")
    ax.set_title(f"Top {TOP_N_EXAMPLES} most copied skills bundling scripts")
    ax.set_xlim(0, tt.repositories.max() * 1.35)
    ax.spines[["top", "right"]].set_visible(False)
    if dup.any():
        fig.text(0.5, 0.01, "Highlighted names appear several times: distinct versions of the same skill.",
                 ha="center", fontsize=11, color="grey")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{OUT_DIR}/fig3_top_copied_skills_with_scripts.png", dpi=200)

    print(f"\nResults and figures saved in {OUT_DIR}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true",
                    help="show the actual columns")
    main(ap.parse_args().inspect)
