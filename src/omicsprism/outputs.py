from __future__ import annotations

# -- Result table file name constants (FAITH-Net core association only) ----------------------
TABLE_FILE_PREFIXES = {
    "metabolite_summary": "T01_FAITH_Metabolite_Summary.csv",
    "causal_network": "T02_FAITH_Causal_Network.csv",
    "all_edges": "T03_FAITH_All_Candidate_Edges.csv",
    "gene_ranking": "T04_FAITH_Gene_Ranking.csv",
    "known_gene_validation": "T05_FAITH_KnownGene_TopK_Validation.csv",
    "gamma_sensitivity": "T06_FAITH_Gamma_Sensitivity.csv",
}

# -- Obsolete file names to clean up in the output directory ---------------------------------
OBSOLETE_TABLE_FILES = (
    "T01_Metabolite_Gene_Scoring_Table.csv",
    "T01b_Metabolite_Screening_Summary.csv",
    "T02_Total_Association_Network.csv",
    "T03_High_Confidence_Network.csv",
    "T04_Key_Gene_Summary.csv",
    "T05_Metabolite_Association_Summary.csv",
    "T06_Association_Network_Cytoscape.csv",
    "T07_Gene_Module_Assignment.csv",
    "T08_Module_Eigengenes.csv",
    "T09_Module_Metabolite_Association.csv",
    "T10_Module_Summary.csv",
    "T99_Metabolite_Gene_Scoring_Audit.csv",
    "T01_LOENet_Metabolite_Summary.csv",
    "T02_LOENet_Causal_Network.csv",
    "T03_LOENet_All_Candidate_Edges.csv",
    "T04_LOENet_Gene_Summary.csv",
    "T05_LOENet_EnvType_Summary.csv",
    "T06_LOENet_KnownGene_Validation.csv",
)

__all__ = [
    "OBSOLETE_TABLE_FILES",
    "TABLE_FILE_PREFIXES",
]
