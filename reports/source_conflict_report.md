# Match Deduplication & Source Conflict Report

**Audit Timestamp**: `2026-09-03T08:36:19.854358+00:00`  
**Research Topic**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang  

---

## 1. Deduplication Summary

- **Total Raw Input Matches**: `286`
- **Unique Composite Keys**: `278`
- **Exact Duplicates Detected & Consolidated**: `0`
- **Conflicting Records Across Sources**: `8`
- **Final Clean Retained Records**: `286`

---

## 2. Duplicate Analysis

Zero exact duplicate records detected across MLBB-API and Liquipedia datasets. Sources complement each other without redundancy.

---

## 3. Conflict Resolution Protocol

The following conflicting records were detected and preserved without silent truncation:
### Conflict: `mplindonesiaseason12__geekfamid_vs_onic__g1__2023-10-15`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Yu Zhong;Baxia;Faramis;Irithel;Rafaela`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Paquito;Akai;Valentina;Karrie;Ruby`
### Conflict: `mplindonesiaseason12__geekfamid_vs_onic__g2__2023-10-15`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `X.Borg;Baxia;Faramis;Irithel;Rafaela`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Paquito;Akai;Valentina;Claude;Ruby`
### Conflict: `mplindonesiaseason12__geekfamid_vs_onic__g3__2023-10-15`
- Source: `Liquipedia MediaWiki API` | Winner: `blue` | Blue Picks: `X.Borg;Baxia;Faramis;Irithel;Rafaela`
- Source: `Liquipedia MediaWiki API` | Winner: `blue` | Blue Picks: `Paquito;Akai;Lylia;Ixia;Mathilda`
### Conflict: `mplindonesiaseason12__geekfamid_vs_onic__g4__2023-10-15`
- Source: `Liquipedia MediaWiki API` | Winner: `blue` | Blue Picks: `Lapu-Lapu;Baxia;Faramis;Irithel;Rafaela`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Paquito;Fredrinn;Lylia;Irithel;Floryn`
### Conflict: `mplindonesiaseason12__geekfamid_vs_onic__g5__2023-10-15`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Yu Zhong;Martis;Novaria;Irithel;Angela`
- Source: `Liquipedia MediaWiki API` | Winner: `blue` | Blue Picks: `Edith;Lancelot;Lylia;Bruno;Mathilda`
### Conflict: `mplindonesiaseason13__evos_vs_onic__g1__2024-06-09`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Barats;Alpha;Luo Yi;Claude;Edith`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Terizla;Lancelot;Valentina;Roger;Minotaur`
### Conflict: `mplindonesiaseason13__evos_vs_onic__g2__2024-06-09`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Terizla;Akai;Valentina;Claude;Edith`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Terizla;Nolan;Valentina;Karrie;Ruby`
### Conflict: `mplindonesiaseason13__evos_vs_onic__g3__2024-06-09`
- Source: `Liquipedia MediaWiki API` | Winner: `blue` | Blue Picks: `Cici;Julian;Angela;Claude;Edith`
- Source: `Liquipedia MediaWiki API` | Winner: `red` | Blue Picks: `Terizla;Ling;Valentina;Karrie;Minotaur`