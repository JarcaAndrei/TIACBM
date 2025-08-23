# TIACBM: Task-Informed Anti-Curriculum by Masking Improves Downstream Performance on Text - ACL 2025 (official repo)

This is the code base for Task-Informed Anti-Curriculum by Masking (TIACBM). 

The open-access paper can be found at: [ACL Anthology](https://aclanthology.org/2025.findings-acl.113/)

## License

This code is released under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

## Citation

If you use our code in your own work, please don't forget to cite the corresponding paper:

```
@inproceedings{jarca-ACL-2025,
    title = "Task-Informed Anti-Curriculum by Masking Improves Downstream Performance on Text",
    author = "Jarca, Andrei and
      Croitoru, Florinel Alin  and
      Ionescu, Radu Tudor",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2025",
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-acl.113/",
    doi = "10.18653/v1/2025.findings-acl.113",
    pages = "2192--2201",
}
```

## Description

Masked language modeling has become a widely adopted unsupervised technique to pre-train large language models (LLMs). However, the process of selecting tokens for masking is random, and the percentage of masked tokens is typically fixed for the entire training process. In this paper, we propose to adjust the masking ratio and to decide which tokens to mask based on a novel task-informed anti-curriculum learning scheme. First, we harness task-specific knowledge about useful and harmful tokens in order to determine which tokens to mask. Second, we propose a cyclic decaying masking ratio, which corresponds to an anti-curriculum schedule (from hard to easy). We exemplify our novel task-informed anti-curriculum by masking (TIACBM) approach across three diverse downstream tasks: sentiment analysis, text classification by topic, and authorship attribution. Our findings suggest that TIACBM enhances the ability of the model to focus on key task-relevant features, contributing to statistically significant performance gains across tasks.

## Implementation

The main TIACBM experiments with their respective best parameters and curricula, can be found in each folder. 

- Prerequisites need to be installed with **pip install -r requirements.txt**, while all experiments are run on Python 3.10.8.
- Experiments using Reuters-21578 require adding the data set manually from: https://www.kaggle.com/nltkdata/reuters (version used by CB-NTR baseline), in a "data" folder, next to the main reuters experiment. The paths can also be changed inside the main files at the beginning.
- Experiments using SST2 require adding the SentiWordNet 3.0 lexicon inside the respective folder, found at: https://github.com/aesuli/SentiWordNet.
- Experiments using PAN19 require changing the "DATA_PATH" at the start of the main file, which links to the path of Problem 00001/00005 downloaded from: https://zenodo.org/records/3530313.
- For running the baselines, mask_probs needs to be adjusted to zeros, thus skipping the masking step.

Beyond those steps, all TIACBM experiments can be run with **python path/to/experiment.py**.

The source files for the Cart-(Stra)-CL++ baselines can be found at TIACBM/cartography_train. Depending on the data set and model, the user needs to gather the sorted json first. Afterwards, at TIACBM/cartography_train/cart_(stra)_cl++/ the user needs to adjust the path to the respective sorted json, and change the learning rates as written in the paper, in case a joint file is used (PAN19). 
