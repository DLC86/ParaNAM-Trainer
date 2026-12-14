# Velocizzare il passo Vulkan: piano

Branch `vulkan-speed` (da `3ec400e`). Obiettivo: accorciare il passo di addestramento sul motore Vulkan senza cambiare
i risultati (identici bit per bit sulla stessa scheda, salvo dove indicato). Riferimento: RX 7600, DC30 dc30_ch2/a,
HyperA2 32×32 rango 4, batch 16, passo in addestramento ~14,5 ms (circa 60 it/s).

## Punto 0: profilo per kernel e per strato (fatto)

`PARANAM_VULKAN_PROFILE=layers` mette una barriera dopo ogni dispatch e un timestamp per kernel e strato
(`layer_wgrad.07`); i motori si chiamano `vk_a2 lite` e `vk_a2 full`. Le barriere in più costano 0,23 ms sul backward
del Full: `layer_dx` e `layer_wgrad` oggi quasi non si sovrappongono. Script di misura (fuori dal repo):
`vstomp_lavoro/vulkan_a2/full/layer_profile.py JOB PNAM [batch] [passi]`.

Prima misura (2026-12-14, 50 passi, ms di GPU per passo):

| parte | ms | quota |
|---|---|---|
| Full backward | 6,80 | 50% |
| — `layer_wgrad` | 3,50 | 26% |
| — `layer_dx` | 1,64 | 12% |
| — `layer_dpre` | 1,59 | 12% |
| Full forward (`layer_fwd` 2,04) | 2,25 | 17% |
| Lite backward (`layer_wgrad` 1,20, `layer_dpre` 0,46, `layer_dx` 0,39) | 2,00 | 15% |
| MRSTFT, due chiamate (`mr_fwd` 1,11, `mr_bwd` 0,54) | 1,86 | 14% |
| Lite forward | 0,61 | 5% |
| **totale GPU** | **13,5** | |

Osservazioni:
- `layer_dpre` fa ~64 FMA per campione ma costa quanto `layer_dx` (~384): è limitato dalla memoria. Fonderlo
  in `layer_dx` toglierebbe quasi tutti i suoi 2,05 ms (Full + Lite), più del previsto.
- Gli strati con K=15 (14 e 15) costano il doppio in `layer_dx` e `layer_wgrad`; gli strati bassi (0-5, più lunghi)
  costano di più in `layer_dpre`.
- La MRSTFT pesa più del previsto (14%), soprattutto la FFT in avanti.

## Lista (ordinata per guadagno atteso, da rivedere dopo ogni misura)

| # | cosa | parte | guadagno stimato | bit identici |
|---|---|---|---|---|
| 1 | dPre del blocco in shared memory dentro `layer_wgrad` (oggi riletto a ogni tap) | wgrad, 4,7 ms | 10-15% | sì, a pari S |
| 2 | `layer_wgrad` diviso per tap: più workgroup, meno riduzioni in serie | wgrad | 5-10% (di più su T4) | sì |
| 3 | Fondere `layer_dpre` dello strato i nella coda di `layer_dx` dello strato i+1 | dpre, 2,05 ms | 10-15% | sì, se resta l'ordine |
| 4 | Gradiente della loss sulla forma d'onda calcolato sulla GPU (oggi l'uscita torna alla CPU e poi risale) | buchi tra forward e backward, ~1 ms | 5-8% | no (cambia dove si somma) |
| 5 | MRSTFT più veloce: FFT reale impacchettata o radix-4 | MRSTFT, 1,86 ms | 4-7% | no |
| 6 | Somma delle 16 finestre sulla GPU (oggi np.sum sulla CPU, 777 KB scaricati a passo) | fine passo | 2-4% | sì, a pari ordine |
| 7 | Forward del Full con le tecniche del backward | `layer_fwd`, 2,0 ms | 3-5% | sì |
| 8 | Train evaluation: somma degli errori sulla GPU o ogni N epoche | 6-7% dell'epoca | 3-6% dell'epoca | sì / cambia cosa si misura |
| 9 | Mezzo batch per volta per la cache (RX 7600, L4; non T4) | backward | 0-10%, incerto | sì |
| 10 | Batch 32 su Kaggle 2×T4 (16 per scheda) | configurazione | da misurare | no (altro batch) |

Ogni passo: misura con `layer_profile.py` prima e dopo, impronte dei gradienti (`tests/paranam/test_vulkan_a2.py`) e
un'epoca di addestramento per il passo reale. Analisi di partenza del backward (idee 1-3 e 9):
`vstomp_lavoro/vulkan_a2/idee/backward_full.md`.
