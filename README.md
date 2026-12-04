# GitSkills: cross-repository reuse of agent skills

This repository contains the analysis code for two research questions on the
[`mvaccargiu/gitskills`](https://huggingface.co/datasets/mvaccargiu/gitskills) dataset
(agent skills, i.e. `SKILL.md` files, collected from GitHub repositories).

| RQ  | Topic                                                         | Code                       |
|-----|---------------------------------------------------------------|----------------------------|
| RQ1 | What share of agent skills exists in only one GitHub repository, and what share is copied into other repositories? | `research_question_1.ipynb` |
| RQ2 | How often do skills bundle executable files, and how widely are these skills copied? | `research_question_2.py`  |

---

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
- **RQ2:** `python research_question_2.py`. Outputs are written to `results/`.

---

## RQ1: Copies of agent skills across repositories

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

---

## RQ2: Popularity and copies of skills with executable files

### Question

**How often do skills bundle executable files, and how widely are these skills copied?**

### Methodology

1. First load seven columns of the artifacts table: the repository, the path, the content
   hash (file_sha), dedup_primary, composition_fetched, has_scripts, and the skill name. No filter is
   applied at this stage, so the table contains all 3,797,117 SKILL.md files.
2. Count the copies of each skill. For each content hash, we count the number of distinct repositories
   that contain a file with that hash. This count is computed on all 3.8 million files (so no copy is
   missed) and several copies inside the same repository count only once.
3. Define the "widely copied" threshold as the top 1% of distinct contents ranked by number of copies,
   which corresponds to 13 repositories or more. 
4. keep one row per distinct skill. We first select one representative per content hash (dedup_primary = 1),
   which gives 1,877,981 distinct skills. We then remove the skills whose folder was not collected
   (composition_fetched = 1), because we cannot tell whether they contain scripts. This removes 1,544 skills,
   less than 0.1%, and leaves 1,876,437 skills. The result is a table with one row per distinct skill, its
   number of copies, and its reuse level. Of these skills, 1,570,707 are unique (found in a single repository),
   285,841 are rarely copied (2 to 12 repositories), and 19,889 are widely copied (13 repositories or more). 


The result is a table with one row per distinct skill, its number of copies and its reuse level:

| Reuse level      | Definition              | Skills    |
|------------------|-------------------------|----------:|
| Unique           | 1 repository            | 1,570,707 |
| Rarely copied    | 2 to 12 repositories    | 285,841   |
| Widely copied    | 13 repositories or more | 19,889    |


### Threats to validity

- Only identical copies are grouped, so a slightly modified copy counts as a distinct skill; the two
  versions of PDF illustrate how this underestimates the reach of a template.
- Bundled files are only collected for one representative per distinct content, so whether or not scripts
  differ between copies is not observed.
- We identify executables by file extension; a bundled script is not necessarily executed by the agent, and
  has_scripts relies on the dataset’s own classification.
- GitSkills covers public repositories only and is a lower bound of the population, however it is a large
  dataset and we found similar results as other researches which give confidence in the representativeness of
  the dataset.
