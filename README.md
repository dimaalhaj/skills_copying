# GitSkills: cross-repository reuse of agent skills

This repository contains the analysis code for two research questions on the
[`mvaccargiu/gitskills`](https://huggingface.co/datasets/mvaccargiu/gitskills) dataset
(agent skills, i.e. `SKILL.md` files, collected from GitHub repositories).

| RQ  | Topic                                                         | Code                       |
|-----|---------------------------------------------------------------|----------------------------|
| RQ1 | How widely are identical skills shared across repositories?   | `research_question_1.ipynb` |
| RQ2 | Do skills bundle executable scripts, and are they copied more?| `research_question_2.py`    |

---

## Repository layout

```
.
├── research_question_1.ipynb        # RQ1 notebook
├── research_question_2.py           # RQ2 script
├── data/
│   └── gitskills_content_reach.csv  # RQ1: one row per distinct content hash
├── figures/
│   └── gitskills_content_reach.pdf  # RQ1: reach chart
└── results/                         # RQ2 outputs
    ├── rq2_results.txt
    ├── rq2_scripts_by_reuse_level.csv
    ├── rq2_executable_types.csv
    ├── rq2_top_skills_with_scripts.csv
    ├── fig1_scripts_by_reuse_level.png
    ├── fig2_executable_types.png
    └── fig3_top_copied_skills_with_scripts.png
```

## Data

Both analyses read parquet files from the Hugging Face dataset `mvaccargiu/gitskills`.

| Table               | Used by  | Content                                                              |
|---------------------|----------|----------------------------------------------------------------------|
| `artifacts`         | RQ1, RQ2 | One row per `SKILL.md` file (3,797,117 files)                        |
| `artifact_siblings` | RQ2      | Files stored next to each representative skill (used to find scripts)|

**Terminology.** A *distinct skill* (or *content*) is a set of `SKILL.md` files with the same
content hash (`file_sha`). The *number of copies* of a skill is the number of distinct
repositories containing a file with that hash. Several copies inside the same repository count once.

## Requirements and how to run

```bash
pip install duckdb pandas numpy matplotlib scipy huggingface_hub
```

An internet connection is required (data is streamed from Hugging Face).

- **RQ1:** open `research_question_1.ipynb` and run all cells. The first run asks for a Hugging Face login
  if no token is found, and caches the data in `.cache/`. Set the environment variable
  `GITSKILLS_REVISION` to pin a specific dataset revision (default: `refs/convert/parquet`).
- **RQ2:** `python research_question_2.py`. Use `--inspect` to print the columns of both tables instead
  of running the analysis. Outputs are written to `results/`.

---

## RQ1: How widely are skills copied across repositories?

### Question

**What share of agent skills exist in only one GitHub repository, and what share is copied into other
repositories?** We also measure how concentrated the sharing is: what share of all
content–repository pairs is attributable to the most widely shared contents?

### Methodology

1. Load the `artifacts` table (4 columns: repository, content hash, skill name, `dedup_primary`).
2. Exclude rows with a missing or blank content hash or repository name (0 rows excluded). Count each
   hash–repository pair once.
3. For each distinct content (hash), count the number of different repositories containing it.
4. Compute the share of skills found in exactly one repository and the share found in two or more.
5. Concentration of cross-repository sharing: we analysed all 1,877,981 distinct `SKILL.md` contents.
   We ranked contents by decreasing repository count, breaking ties by hash. We selected the top 1%,
   5% and 10% (rounding up the number of contents selected at each threshold), summed the repository
   counts of each selection and divided this sum by the total number of content–repository pairs
   in the dataset (3,127,142).
6. Draw the reach chart and list the ten most copied skills.

### Results

**Frequency.** 83.7% of distinct skill contents exist in a single repository, and 16.3% are copied in
two or more repositories.

| Repositories containing the content | Distinct contents | Distinct contents (%) | Content–repository pairs (%) |
|-------------------------------------|------------------:|----------------------:|-----------------------------:|
| 1                                   | 1,571,893         | 83.70                 | 50.27                        |
| 2                                   | 172,624           | 9.19                  | 11.04                        |
| 3–5                                 | 85,847            | 4.57                  | 9.86                         |
| 6–10                                | 24,142            | 1.29                  | 5.71                         |
| 11+                                 | 23,475            | 1.25                  | 23.13                        |

**Concentration.** The most widely shared contents account for a disproportionate share of repository
occurrences. The top 1%, 5% and 10% of contents (ranked by repository count) account for **21.35%,
34.90% and 42.17%** of all content–repository pairs, respectively. The top 10% alone accounts for more
than two-fifths of all pairs.

**Most copied skills.** Copying is concentrated in a small set of skills. The ten most copied
appear in 555 to 951 repositories each:

| Rank | Skill                            | Repositories |
|-----:|----------------------------------|-------------:|
| 1    | `frontend-design`                | 951          |
| 2    | `verification-before-completion` | 914          |
| 3    | `webapp-testing`                 | 781          |
| 4    | `pdf`                            | 661          |
| 5    | `systematic-debugging`           | 656          |
| 6    | `receiving-code-review`          | 584          |
| 7    | `fastapi`                        | 573          |
| 8    | `test-driven-development`        | 571          |
| 9    | `pptx`                           | 564          |
| 10   | `mcp-builder`                    | 555          |

Most of these look like general-purpose skills (design, debugging, testing, document handling).
Testing whether general-purpose skills really have a greater reach than task-specific ones would
require a documented classification of skills on a suitable sample, which we did not perform.

### Threats to validity

- **Only identical copies are detected.** Skills are matched by exact content hash, so an edited copy
  counts as a different skill. Our reuse figures are therefore a lower bound on true reuse.
- **Provenance is unknown.** Shared content can come from forks or common templates, and the counts do
  not show where a skill originated or in which direction it was copied.

---

## RQ2: Do skills bundle executable scripts, and are they copied more?

### Question

**How often do skills bundle executable scripts, which types of scripts, and are skills with scripts
copied more widely than skills without?**

### Methodology

**Preprocessing**

1. **Load.** We load seven columns of the `artifacts` table: the repository, the path, the content hash
   (`file_sha`), `dedup_primary`, `composition_fetched`, `has_scripts`, and the skill name. No filter is
   applied at this stage, so the table contains all 3,797,117 `SKILL.md` files.
2. **Count copies.** For each content hash, we count the number of distinct repositories that contain a
   file with that hash. This is computed on all 3.8 million files (so no copy is missed), and several
   copies inside the same repository count only once.
3. **"Widely copied" threshold.** We define "widely copied" as the top 1% of distinct contents ranked by
   number of copies, which corresponds to **13 repositories or more** (same threshold as RQ1's top 1%
   logic, applied to the number of copies).
4. **One row per distinct skill.** We select one representative per content hash (`dedup_primary = 1`),
   which gives 1,877,981 distinct skills. We then keep only the skills whose folder was collected
   (`composition_fetched = 1`), because for the others we cannot tell whether they contain scripts. This
   removes 1,544 skills (less than 0.1%) and leaves **1,876,437 skills**.

The result is a table with one row per distinct skill, its number of copies and its reuse level:

| Reuse level      | Definition              | Skills    |
|------------------|-------------------------|----------:|
| Unique           | 1 repository            | 1,570,707 |
| Rarely copied    | 2 to 12 repositories    | 285,841   |
| Widely copied    | 13 repositories or more | 19,889    |

**Executable files.** For each representative skill, we look at the files stored next to its `SKILL.md`
(`artifact_siblings` table) and classify them by extension:

| Type       | Extensions                    |
|------------|-------------------------------|
| Python     | `.py`                         |
| Shell      | `.sh`, `.bash`, `.zsh`        |
| JS/TS      | `.js`, `.mjs`, `.cjs`, `.ts`  |
| PowerShell | `.ps1`                        |
| Ruby, Go, Perl | `.rb`, `.go`, `.pl` (grouped as "Other" in Figure 2) |

**Analysis**

- *Part 1, prevalence:* share of skills with `has_scripts`, breakdown by script type (a skill can
  contain several types), and number of executable files per skill (median and IQR).
- *Part 2, reuse:*
  - copy counts of skills with vs. without scripts: Mann-Whitney U test, with Cliff's delta as effect size;
  - share of skills copied in at least 2 repositories, with vs. without scripts: chi-square test,
    with Cramér's V;
  - share of skills with scripts per reuse level (unique / rarely / widely copied): chi-square test,
    with Cramér's V;
  - number of repositories containing at least one skill with scripts;
  - the ten most copied skills with scripts.

Effect-size labels use Romano et al. thresholds for Cliff's delta and Cohen's thresholds (adjusted to the
table size) for Cramér's V.

### Results

> To be completed from `results/rq2_results.txt`.

- Prevalence of skills bundling scripts: **[X]%** ([N] skills)
- Most common script type: **[type]** ([X]% of skills with scripts); executable files per skill: median [X], IQR [[Q1]–[Q3]]
- Copies per skill, with scripts vs. without: median [X] vs. [X] (Mann-Whitney U, p = [..], Cliff's delta = [..], [magnitude])
- Copied in at least 2 repositories: [X]% with scripts vs. [X]% without (chi-square, p = [..], Cramér's V = [..])
- Share of skills with scripts by reuse level: unique [X]%, rarely copied [X]%, widely copied [X]%
- Repositories containing at least one skill with scripts: [N] of [N] ([X]%)

Figures: `fig1_scripts_by_reuse_level.png`, `fig2_executable_types.png`,
`fig3_top_copied_skills_with_scripts.png`.

### Threats to validity

- **Identical copies only** (as in RQ1): edited copies are counted as different skills.
- **Scripts are detected by file extension.** Scripts without an extension, or with an extension outside
  the list above, are missed, and a file with a listed extension is not necessarily executed by the skill.
- **Skills without collected folders are excluded** (1,544 skills, less than 0.1%), because their
  composition is unknown.
- **One representative per content.** A skill's folder is taken from a single repository (the first by
  name). Identical `SKILL.md` files in other repositories may be bundled with different scripts.
- **Large samples make p-values tiny.** With about 1.9 million skills, almost any difference is
  statistically significant, so conclusions rely on the effect sizes (Cliff's delta, Cramér's V).
