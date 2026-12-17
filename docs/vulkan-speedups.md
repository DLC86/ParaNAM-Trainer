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

## Punto 1: dPre in shared memory dentro `layer_wgrad` (provato, scartato)

Cache privata per corsia (`C*64*S` float in shared, niente barriere), risultati identici bit per bit in tutte le
varianti. Diff conservato in `vstomp_lavoro/vulkan_a2/speed/idea1_dpre_cache.diff`. `layer_wgrad`, ms per passo
(RX 7600, batch 16):

| S | cache | Full | Lite |
|---|---|---|---|
| 16 | no (oggi) | **3,51** | 1,20 |
| 16 | sì | 3,54 | 1,40 (backward +0,2) |
| 8 | no | 4,00 | 1,19 |
| 8 | sì | 5,54 | 1,02 |
| 4 | no | 5,00 | 1,26 |
| 4 | sì | 5,92 | **0,92** |

Sulla RX 7600 le riletture di dPre arrivano già dalla cache della GPU, e i 32 KB per gruppo tolgono occupazione:
nessun guadagno sul Full. Solo il Lite guadagna, con S=4 e cache, 0,28 ms (~2% del passo), ma cambia i bit del Lite.
Da notare: S più piccolo (più riduzioni per campione) rallenta molto il Full, quindi a pesare sono le riduzioni con
`subgroupAdd`, non le letture: è l'argomento dell'idea 2. Su T4 (L2 da 4 MB) la cache potrebbe rendere: non misurato.

## Punto 2: `layer_wgrad` diviso per tap (fatto)

`SPLIT` (costante di specializzazione, `PARANAM_VULKAN_WGRAD_SPLIT=0` per tornare indietro): K+1 workgroup per
blocco, uno per tap più uno per bias e pesi 1x1, invece di un workgroup che fa tutte le passate in fila. Ogni peso
viene ancora da un solo workgroup con le stesse somme nello stesso ordine: impronte identiche in tutte e quattro le
varianti (SHARED 0/1, S 16/8). GPU per passo, 50 passi:

| | senza | con |
|---|---|---|
| Full backward | 6,90 | 6,76 |
| — `layer_wgrad` Full | 3,59 | 3,37 |
| Lite backward | 2,02 | 1,63 |
| **totale** | **13,71** | **13,20 (−3,8%)** |

Meno del previsto sul Full: le riduzioni restano le stesse, solo più in parallelo. Su T4 (occupazione bassa) potrebbe
rendere di più: da misurare.

## Punto 3: `layer_dpre` fuso nella coda di `layer_dx` (provato, scartato)

`layer_dx` dello strato i calcola anche il dPre dello strato i-1 dal gradiente appena calcolato (dPre a doppio
buffer, W1 in shared); `layer_dpre` resta solo per lo strato 22. Impronte identiche in tutte le varianti. Diff in
`vstomp_lavoro/vulkan_a2/speed/idea3_fuse_dpre.diff`. GPU per passo (sopra il punto 2):

| | separati | fusi |
|---|---|---|
| Full: `layer_dx` + `layer_dpre` | 1,69 + 1,63 | 3,83 + 0,03 |
| Full: `layer_wgrad` | 3,37 | 3,92 |
| Lite backward | 1,65 | 1,53 |
| **totale** | **13,24** | **14,02** |

Sul Full il kernel fuso costa più della somma dei due (strato 2: 0,079 + 0,099 → 0,196 ms), anche con i cicli
srotolati: probabilmente meno onde in volo (più registri per `layer_dx`) e il secondo buffer di dPre (7,4 MB) che
spinge fuori dalla Infinity Cache, come suggerisce `layer_wgrad` più lento. Sul Lite guadagna 0,12 ms (~1%): non
vale la complessità.

## Punto 4: gradiente della loss sulla GPU (misurato prima di farlo, scartato)

Passo vero (`VulkanPair.step`, Lite e Full in parallelo sui loro thread, dopo il punto 2), 300 passi, script
`vstomp_lavoro/vulkan_a2/speed/step_real.py`:

| loss | ms per passo | it/s (solo passo) |
|---|---|---|
| completa (dual_file_esr sulla CPU + MRSTFT sulla GPU) | 13,94 | 71,8 |
| solo forma d'onda sulla CPU | 12,28 | 81,4 |
| nessuna (gradiente costante) | 12,13 | 82,5 |

La loss sulla forma d'onda costa 0,15 ms per passo (~1%): portarla sulla GPU non vale il lavoro. La MRSTFT invece
costa 1,66 ms ed è sul percorso critico: è il punto 5. Senza loss restano ~0,8 ms oltre il tempo GPU dei due modelli
(11,3 ms): i buchi rimasti sono pochi. Nota: ogni motore (Lite, Full, due MRSTFT) apre il suo VkDevice; le code
lavorano in parallelo sulla GPU, per questo la somma dei loro tempi GPU (~17 ms) supera il passo.

## Punto 5: MRSTFT con metà delle FFT (fatto)

- `mr_fwd`: target e predizione in una sola FFT complessa (target parte reale, predizione immaginaria), separati con
  la simmetria hermitiana. 1,11 → 0,60 ms.
- `mr_bwd`: due frame per ogni FFT inversa (IFFT(A + iB) = a + ib), metà dei workgroup. 0,57 → 0,34 ms.

MRSTFT 1,86 → 1,19 ms per passo; passo vero (`step_real.py`) 13,94 → 13,41 ms. Precisione: scarto relativo L2 dal
riferimento NumPy 6,99e-4 contro 6,88e-4 di prima (lo scarto float32 che c'era già fra NumPy, CPU nativa e GPU); i
test passano. Non è più identico bit per bit al motore precedente.

Addestramento vero, DC30 ricetta B + wd 4e-5, epoche 1-2 (stessi semi), motore col punto 2:

| | epoca (s) | it/s | val Full ep 1 / 2 | val Lite ep 1 / 2 |
|---|---|---|---|---|
| MRSTFT vecchia | 84,2 / 85,0 | 60,6 | 0,0885 / 0,0717 | 0,0718 / 0,0666 |
| MRSTFT nuova | 79,1 / 78,1 | 63,3 | 0,0483 / 0,0603 | 0,0734 / 0,0623 |
| controllo: vecchia con S=8 | | | 0,0780 / 0,0585 | 0,0930 / 0,0558 |

Nelle prime epoche l'addestramento amplifica anche le differenze nell'ultimo bit: il controllo (solo un altro ordine
delle somme di `layer_wgrad`) si allontana dal vecchio quanto la MRSTFT nuova. Quindi equivalente. Passo Vulkan
dell'epoca 69,2 → 64,9 s (−6%).

## Lista (ordinata per guadagno atteso, da rivedere dopo ogni misura)

| # | cosa | parte | guadagno stimato | bit identici |
|---|---|---|---|---|
| 1 | ~~dPre in shared memory dentro `layer_wgrad`~~ provato: nessun guadagno su RX 7600 (vedi sopra) | wgrad | 0% (Lite S=4: 2%) | sì |
| 2 | ~~`layer_wgrad` diviso per tap~~ fatto (vedi sopra) | wgrad | 3,8% | sì |
| 3 | ~~Fondere `layer_dpre` nella coda di `layer_dx`~~ provato: peggiora il Full (vedi sopra) | dpre | −6% sul Full | sì |
| 4 | ~~Gradiente della loss sulla GPU~~ misurato: la loss sulla CPU costa 0,15 ms (~1%) | | ~1% | |
| 5 | ~~MRSTFT più veloce~~ fatto: metà delle FFT (vedi sopra) | MRSTFT | 6% dell'epoca | no |
| 6 | Somma delle 16 finestre sulla GPU (oggi np.sum sulla CPU, 777 KB scaricati a passo) | fine passo | 2-4% | sì, a pari ordine |
| 7 | Forward del Full con le tecniche del backward | `layer_fwd`, 2,0 ms | 3-5% | sì |
| 8 | Train evaluation: somma degli errori sulla GPU o ogni N epoche | 6-7% dell'epoca | 3-6% dell'epoca | sì / cambia cosa si misura |
| 9 | Mezzo batch per volta per la cache (RX 7600, L4; non T4) | backward | 0-10%, incerto | sì |
| 10 | Batch 32 su Kaggle 2×T4 (16 per scheda) | configurazione | da misurare | no (altro batch) |

Ogni passo: misura con `layer_profile.py` prima e dopo, impronte dei gradienti (`tests/paranam/test_vulkan_a2.py`) e
un'epoca di addestramento per il passo reale. Analisi di partenza del backward (idee 1-3 e 9):
`vstomp_lavoro/vulkan_a2/idee/backward_full.md`.

## Fase 2 (idee, non provate): usare più calcolo per byte

I kernel usano ~11% della potenza di calcolo della RX 7600: il modello è piccolo (8 canali, 6 tap) e fa poche
decine di operazioni per byte letto, contro le ~75 che servirebbero per essere limitati dai calcoli. Per accorciare
il passo bisogna leggere meno byte o fare più calcoli per byte letto. Il punto 8 (train evaluation, ~7% dell'epoca,
~2 minuti su 40 epoche) e il 7 (forward del Full, 2-3% incerto) restano in lista con priorità bassa.

1. **Memoria a 16 bit, calcoli a 32** (sottoinsieme della mixed precision di PyTorch): attivazioni in fp16;
   gradienti intermedi del backward in bf16, o fp16 con un fattore di scala come il GradScaler (sono piccoli,
   l'fp16 va a zero sotto ~6e-8); somme dei gradienti dei pesi, pesi e Adam in fp32. Traffico dimezzato:
   kernel fino a 1,5-2× più veloci. Rischio: qualità, mai verificata su NAM/ParaNAM (oggi `precision: 32-true`).
   Da provare con un addestramento intero: ESR finale, stabilità, ascolto. Prima candidata.
2. **Più strati per dispatch**: un workgroup porta un pezzo di segnale attraverso più strati tenendo gli intermedi
   in shared memory. Fattibile per le dilatazioni piccole (1, 3, 7, 17), non per 101 e 239. Complesso, bit identico.
3. **Ricalcolare invece di salvare**: alcune attivazioni del forward ricalcolate nel backward invece di essere
   scritte e rilette. Più calcoli (avanzano), meno memoria. Guadagno incerto, può restare bit identico.

### Prova veloce fp16 (solo velocità, 2026-12-14)

Diff in `vstomp_lavoro/vulkan_a2/speed/idea_fp16.diff` (interruttore `PARANAM_VULKAN_FP16=1`, spec constant H16):
x, act, dPre e dX in fp16 nel buffer, calcoli in fp32, niente fattore di scala. Passo vero 13,37 → 11,2 ms
(75 → 89 it/s, −16%). Il guadagno viene da `layer_dpre` (Full 1,67 → 0,81 ms, Lite 0,49 → 0,26) e dal backward
del Lite; `layer_fwd`, `layer_dx` Full e `layer_wgrad` Full restano uguali. Errori con fp16 acceso: uscite ~4e-4
relativo (arrotondamento), gradienti 4-6% relativo senza scala: per la versione vera servono bf16 o fp16 scalato
per i gradienti, e un addestramento completo per giudicare la qualità. Da sistemare: le capability fp16 sono
dichiarate negli shader anche dove il device non le supporta.

## Memoria a 16 bit (branch `vulkan-fp16`)

Opzione dell'app «16-bit GPU memory (experimental)», spenta di default (o `PARANAM_VULKAN_FP16=1`): attivazioni (x, act) in fp16, gradienti di strato (dPre, dX) in bf16, calcoli, somme dei pesi
e Adam in fp32. Sono le varianti `*_h16` dei sei kernel che toccano quei buffer; serve solo
`storageBuffer16BitAccess`. Senza la variabile i risultati sono identici bit per bit a prima.

Passo vero (`step_real.py`, RX 7600, batch 16): 13,4 → 11,45 ms (−15%).

Scarto da fp32 su pesi e audio veri del DC30: uscite 1-6e-3 relativo, gradiente dei pesi 1-7e-3. Con segnali casuali
il gradiente del rechannel arriva al 13% (la somma quasi si annulla).

Correzione alla prova veloce sopra: il 4-6% sui gradienti non veniva dalla mancanza di scala ma da un indirizzo
sbagliato in `rech_wgrad` (scostamento raddoppiato). Corretto, con un test che controlla il gradiente per gruppo.

### Addestramento intero (DC30 dc30_ch2/a, ricetta B + wd 4e-5, 100 epoche, stesso job e semi)

Riferimento fp32 del 14/12 (motore di allora, MRSTFT con tutte le FFT). Modelli esportati (checkpoint scelti),
valutati in PyTorch fp32 cattura per cattura; ESR mediana fp32 / 16 bit:

| | Full | Lite |
|---|---|---|
| validation (18) | 0,0058 / 0,0055 | 0,0141 / 0,0146 |
| train (360) | 0,0133 / 0,0127 | 0,0279 / 0,0291 |

Alla pari: il Full è appena meglio a 16 bit, il Lite appena peggio (~4% sulla mediana train), con un solo
addestramento per parte. Nessuna instabilità. Ascolto: da fare.

Velocità: ~79 it/s di solo training nelle prime epoche (vulkan-speed fp32 ~65). Dopo l'epoca 50 il passo GPU è
salito del 19% (riferimento fp32: ~7%). Con pesi iniziali o finali il passo di banco è lo stesso, quindi non sono i
valori; l'ipotesi è la frequenza della scheda sotto carico prolungato, non verificata.
