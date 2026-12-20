# GitSkills: cross-repository reuse of agent skills

Analysis code for two research questions on the [mvaccargiu/gitskills](https://huggingface.co/datasets/mvaccargiu/gitskills) dataset (agent skills, i.e. `SKILL.md` files, collected from GitHub repositories).


| RQ  | Topic                                                         | Code                       |
|-----|---------------------------------------------------------------|----------------------------|
| RQ1 | How prevalent and how concentrated is the copying of agent skills across GitHub repositories? | `research_question_1.ipynb` |
| RQ2 | Are skills that bundle executable scripts copied differently from instruction-only skills? | `research_question_2.ipynb`  |

---

## Data

| Table               | Used by  | Content                                                              |
|---------------------|----------|----------------------------------------------------------------------|
| `artifacts`         | RQ1, RQ2 | One row per `SKILL.md` file (3,797,117 files)                        |
| `artifact_siblings` | RQ2      | Files stored next to each representative skill (used to find scripts)|

Both analyses read the same dataset revision: `refs/convert/parquet` by default, or the revision given in the environment variable `GITSKILLS_REVISION`. The resolved commit hash is printed by both.

**Terminology.** A *skill* (distinct content) is the set of `SKILL.md` files with the same content hash (`file_sha`). Its *copy count* is the number of distinct repositories containing a file with that hash; several copies in one repository count once. A *content–repository pair* is one distinct (hash, repository) combination.

## Requirements and how to run

```bash
pip install duckdb pandas numpy matplotlib scipy huggingface_hub
```

An internet connection is required (data is streamed from Hugging Face).

- **RQ1:** open `research_question_1.ipynb` and run all cells. The first run asks for a Hugging Face login
  if no token is found, and caches the data in `.cache/`. Set the environment variable
  `GITSKILLS_REVISION` to pin a specific dataset revision (default: `refs/convert/parquet`). Outputs are written to `results/`.
- **RQ2:** open `research_question_2.ipynb` and run all cells. Outputs are written to `results/`.

---

## RQ1: How prevalent and how concentrated is the copying of agent skills across GitHub repositories?

### Methodology
1. Load 4 columns of `artifacts`: repository, content hash, skill name, `dedup_primary`.
2. Exclude rows with a missing or blank hash or repository (0 rows excluded). Count each hash–repository pair once.
3. For each content, count the distinct repositories containing it (1,877,981 contents, 3,127,142 pairs).
4. Report the share of contents in one vs. ≥ 2 repositories, and the share of contents and of pairs per reach group.
5. **Concentration (rank-based):** rank contents by decreasing repository count (ties broken by hash), take the top 1%, 5% and 10% (number of contents rounded up), and divide their summed repository counts by the total number of pairs.
6. **Widely copied (value-based):** a content is widely copied if its copy count is at least the 99th percentile of all copy counts, i.e. ≥ 13 repositories. This threshold is shared with RQ2 but computed independently in each file.
7. Produce the reach chart (`gitskills_content_reach.pdf`), the cumulative concentration curve (`gitskills_cumulative.pdf`), and the ten most copied skills.

### Results
83.7% of distinct contents exist in a single repository; 16.3% are copied into two or more, and these contribute 49.7% of all pairs.

| Repositories | Distinct contents | Contents (%) | Pairs (%) |
|---|---|---|---|
| 1 | 1,571,893 | 83.70 | 50.27 |
| 2 | 172,624 | 9.19 | 11.04 |
| 3–5 | 85,847 | 4.57 | 9.86 |
| 6–10 | 24,142 | 1.29 | 5.71 |
| 11+ | 23,475 | 1.25 | 23.13 |

**Concentration.** The top 1%, 5% and 10% of contents account for 21.35%, 34.90% and 42.17% of all pairs. The 19,925 widely copied contents (≥ 13 repositories, 1.06%) account for 21.83%.

**Most copied skills.**

| Rank | Skill | Repositories |
|---|---|---|
| 1 | frontend-design | 951 |
| 2 | verification-before-completion | 914 |
| 3 | webapp-testing | 781 |
| 4 | pdf | 661 |
| 5 | systematic-debugging | 656 |
| 6 | receiving-code-review | 584 |
| 7 | fastapi | 573 |
| 8 | test-driven-development | 571 |
| 9 | pptx | 564 |
| 10 | mcp-builder | 555 |

Most of these look general-purpose (design, debugging, testing, document handling); we did not classify skills systematically, so this is an observation, not a tested result.

## RQ2: Are skills that bundle executable scripts copied differently from instruction-only skills?

### Methodology
1. Load 7 columns of `artifacts` for all 3,797,117 files: repository, path, hash, `dedup_primary`, `composition_fetched`, `has_scripts`, name.
2. Compute the copy count of each content on all files, so no copy is missed.
3. Widely copied threshold: 99th percentile of the copy count over all 1,877,981 contents (≥ 13 repositories).
4. Keep one representative per content (`dedup_primary = 1`, 1,877,981 skills) and drop the 1,544 (< 0.1%) whose folder was not collected (`composition_fetched ≠ 1`), leaving 1,876,437 skills.
5. A skill *has scripts* if the dataset's `has_scripts` flag is set. Among these skills, executable types are assigned from the file extension of sibling files (Python, Shell, JS/TS, PowerShell, Ruby, Go, Perl).
6. Compare skills with and without scripts: copy count (Mann–Whitney U, Cliff's δ), share copied in ≥ 2 repositories (χ², Cramér's V), and share with scripts per reuse level (χ², Cramér's V).
7. Concentration among skills with scripts (same rank-based rule as RQ1), repository reach, and the ten most copied skills with scripts.

| Reuse level | Definition | Skills |
|---|---|---|
| Unique | 1 repository | 1,570,707 |
| Rarely copied | 2–12 repositories | 285,841 |
| Widely copied | ≥ 13 repositories | 19,889 |

### Results
- **Prevalence.** 214,507 skills (11.4%) bundle scripts. Types: Python TODO%, Shell TODO%, JS/TS TODO%, PowerShell TODO%, Other TODO% (a skill can have several).
- **Copied or not.** 15.8% of skills with scripts vs. 16.4% without are copied into ≥ 2 repositories (χ² = 46.1, p < 0.001, Cramér's V = 0.005, negligible).
- **Copy count.** Median 1 (IQR [1, 1]) in both groups; Mann–Whitney U p = 0.016, Cliff's δ = −0.002 (negligible).
- **By reuse level.** 11.5% of unique, 10.7% of rarely copied and 16.2% of widely copied skills bundle scripts (χ² = 608.1, df = 2, p < 0.001, V = 0.018, negligible).
- **Concentration.** The top 1%, 5% and 10% of skills with scripts account for 21.50%, 38.89% and 46.91% of their pairs; the 15.8% that are copied account for 53.32%.
- **Reach.** At least one skill with scripts appears in 83,062 of 282,200 repositories (29.4%). Two distinct versions of `pdf` are among the ten most copied (661 and 493 repositories).

## Threats to validity
- Only identical copies are grouped; a slightly modified copy counts as a distinct skill (e.g. the two versions of `pdf`), which underestimates the reach of templates.
- Bundled files are collected for one representative per content, so differences in scripts between copies are not observed.
- Executable types come from file extensions, and `has_scripts` is the dataset's own classification; a bundled script is not necessarily executed by the agent.
- Copy counts may include fork lineage; its effect was not measured.
- GitSkills covers public repositories only, so the results are a lower bound.
