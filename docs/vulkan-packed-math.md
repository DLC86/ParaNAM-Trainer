# Packed math (FP16 a coppie) nel motore Vulkan: piano

Branch `vulkan-packed`, da `vulkan-fp16`. Obiettivo: fare due operazioni a 16 bit per istruzione (`f16vec2`) nei
kernel dove pesa il calcolo, e tenerlo solo se accorcia davvero il passo senza peggiorare il modello.

## Punto di partenza

- `vulkan-fp16` salva in 16 bit attivazioni (fp16) e gradienti di strato (bf16); **i calcoli sono tutti a 32 bit**.
  Passo sulla RX 7600, batch 16: ~11,4 ms (banco `step_real.py`: 11,0 ms a scheda fredda).
- La scheda supporta `shaderFloat16`, `shaderInt16`, `shaderSubgroupExtendedTypes` (RX 7600).
- I kernel usano circa l'11% della potenza di calcolo della scheda (`docs/vulkan-speedups.md`, fase 2): il limite
  è soprattutto la memoria. **Il guadagno atteso è piccolo e incerto**; per questo si parte da un solo kernel.

Profilo di riferimento (32 bit, ms di GPU per passo, da `vulkan-speedups.md`):

| kernel | Full | Lite | calcolo o memoria |
|---|---|---|---|
| `layer_wgrad` | 3,4 | ~1,0 | calcolo + riduzioni fra thread |
| `layer_fwd` | 2,0 | ~0,6 | calcolo (C×C×K moltiplicazioni per campione, pesi in shared) |
| `layer_dx` | 1,7 | 0,4 | calcolo |
| `layer_dpre` | 1,6 (0,8 a 16 bit) | 0,5 (0,3) | memoria |

## Regole

- Opzione separata, spenta di default: `PARANAM_VULKAN_PACKED=1`, valida solo con la memoria a 16 bit.
  Varianti di shader a parte, come `*_h16`: senza l'opzione il codice compilato non cambia.
- Serve `shaderFloat16`; se manca, si va con i calcoli a 32 bit e un avviso.
- Nell'app la casella «16-bit GPU training (experimental)» accende memoria a 16 bit e packed insieme; le due
  variabili restano separate per misurarli uno alla volta, e se già impostate vincono sulla casella.
- Le somme dei gradienti dei pesi, i pesi e Adam restano a 32 bit.

## Fasi

### 0. Misura di base
Profilo per kernel (`PARANAM_VULKAN_PROFILE=layers`, `full/layer_profile.py`) con `PARANAM_VULKAN_FP16=1`, a scheda
fredda. Sostituisce la tabella sopra, che è a 32 bit.

### 1. Prova su `layer_fwd` (l'unica decisa)
- I canali di uscita a coppie: `pre` diventa 4 `f16vec2` (Full, C=8), pesi in shared come `f16vec2` (metà spazio),
  l'ingresso scalare replicato nelle due corsie. Il Lite (C=3) ha un canale spaiato: coppia con uno zero.
- Due versioni da confrontare:
  a. accumulo in fp16 (il massimo di velocità);
  b. prodotti in fp16 e somma in fp32 a gruppi di tap (meno errore, meno guadagno).
- Misure: tempo di `layer_fwd`, passo vero (`step_real.py`), errore di uscite e gradienti rispetto a fp32 su pesi e
  audio veri (`fp16/error.py`), per blocco di parametri (`fp16/probe.py`).

**Si scarta se** `layer_fwd` Full guadagna meno del 15% (meno di ~3% del passo), **oppure** l'errore relativo delle
uscite supera 1e-2 (con la sola memoria a 16 bit è 1-6e-3).

### 2. `layer_dx`
Solo se la fase 1 passa. Stessa tecnica e stesse soglie. Qui l'errore finisce nei gradienti: guardare il blocco
`conv` e il rechannel.

### 3. `layer_wgrad` (probabilmente no)
Migliaia di addendi che quasi si annullano: l'accumulo resta a 32 bit, quindi il packed math toglie poco. Si
valuta solo se le fasi 1-2 mostrano un guadagno molto più alto del previsto.

`layer_dpre` si salta: è limitato dalla memoria.

### 4. Qualità
Solo se il passo si accorcia di almeno il 10% rispetto a `vulkan-fp16`: addestramento intero DC30 (ricetta B +
wd 4e-5, 100 epoche, circa 2 ore di GPU), ESR dei modelli esportati valutata in fp32 cattura per cattura contro le
due corse già fatte (32 bit e 16 bit).

## Test

In `tests/paranam/test_vulkan_a2.py`: gradiente per gruppo di parametri contro la Fast CPU (come il test a 16 bit),
e senza l'opzione risultati identici bit per bit.

## Risultati

### Fase 0 (memoria a 16 bit, RX 7600, batch 16)
`layer_fwd` 1,87 ms (Full) e 0,41 ms (Lite) su ~10,4 ms di GPU per passo.

### Fase 1 (passata)
| `layer_fwd`, ms | senza | somma fp16 | somma fp32 per canale d'ingresso |
|---|---|---|---|
| Full | 1,87 | 1,77 | 1,35 (-28%) |
| Lite | 0,41 | 0,41 | 0,46 |

Resta solo la somma fp32, e solo per il Full (`PARANAM_VULKAN_PACKED=1`). Passo vero (`step_real.py`, 4 giri
alternati): 11,48 -> 10,68 ms (-7%). Errore da fp32 sul Full: uscite 1,5-6e-3 (soglia 1e-2), gradiente dei pesi
0,9-1,8% (con la sola memoria a 16 bit era 0,3-0,5%).

### Fase 2 (`layer_dx`): ostacolo
I gradienti di strato sono in bf16, su cui non c'è aritmetica: per il packed math andrebbero convertiti in fp16, che
sotto 6e-5 perde precisione e sotto 6e-8 va a zero, e i gradienti sono circa 1e-6. Serve un fattore di scala (passato
al kernel dall'host), da provare prima di scrivere il kernel.

### Fase 2 con la scala (passata)
Ogni finestra ha una scala, potenza di 2, che l'host calcola dall'errore in uscita: max|errore| portato a ~2^-4. Il
kernel moltiplica dPre, somma in fp16 i K tap di ogni canale e divide prima della somma fp32. Con i pesi finali del
DC30 l'errore è piatto da 2^-12 a 2^6; sotto si azzera, da 2^8 va in overflow (NaN). Con pesi iniziali e con un altro
modello 2^-4 resta nella zona piatta. `PARANAM_VULKAN_DX_SCALE` serve solo a tarare.

| RX 7600, batch 16 | 16 bit | + packed `layer_fwd` | + packed `layer_dx` |
|---|---|---|---|
| passo (`step_real.py`, 4 giri alternati) | 11,16 ms | 10,57 ms | 10,11 ms |

`layer_dx` Full 1,61 -> 1,21 ms (-25%). Il passo si accorcia in tutto del 9,4% rispetto a `vulkan-fp16` (la soglia
per l'addestramento intero era il 10%). Errore da fp32 invariato rispetto al solo forward packed: `layer_dx` non ne
aggiunge di visibile.

Rischio da tenere d'occhio: un overflow darebbe gradienti NaN, che il worker salta senza fermarsi
(`check_nonfinite_gradients`); in un addestramento intero va controllato il conteggio dei batch saltati.

### Fase 4: addestramento intero (DC30, ricetta B + wd 4e-5, 100 epoche, stesso job e semi)

Modelli esportati, valutati in PyTorch fp32 cattura per cattura. ESR fp32 (14/12) / 16 bit / 16 bit + packed:

| | Full mediana | Full media | Lite mediana | Lite media |
|---|---|---|---|---|
| validation (18) | 0,0058 / 0,0055 / 0,0059 | 0,0087 / 0,0077 / 0,0085 | 0,0141 / 0,0146 / 0,0142 | 0,0189 / 0,0191 / 0,0184 |
| train (360) | 0,0133 / 0,0127 / 0,0134 | 0,0147 / 0,0141 / 0,0147 | 0,0279 / 0,0291 / 0,0284 | 0,0318 / 0,0330 / 0,0320 |

Il modello packed è alla pari col riferimento fp32. Sul Full è circa il 5% peggio della corsa a soli 16 bit (meglio su
31 catture train su 360), sul Lite un po' meglio: con un solo addestramento per parte non si distingue un effetto
del packed dalla variazione fra corse. Nessun NaN nel log e modello finale sano (il job non controlla i gradienti non
finiti: un overflow sarebbe finito nei pesi). Ascolto: da fare.

Tempi, rispetto alla corsa a 16 bit: passo GPU 11,4 -> 10,2 ms alla prima epoca (-10%), epoca 75 74 -> 65 s, totale
7149 -> 6561 s (-8%). Il rallentamento a fine corsa c'è anche qui, più forte nell'ultima epoca (96 s contro 83).

## Idea da provare: attivazioni a 8 bit

Salvare x e act in int8 (con una scala per strato e per finestra) dimezzerebbe di nuovo il loro traffico rispetto a
fp16; i calcoli resterebbero in fp16 o fp32. La RX 7600 ha anche il prodotto scalare a 4 vie in int8, ma per i
gradienti e per addestrare in int8 non ci contiamo: sono piccoli e con valori molto diversi fra loro.

Prova a basso costo, prima di scrivere un kernel: nel motore a 32 bit arrotondare x e act a 8 bit (emulazione, senza
cambiare dove stanno i dati) e misurare l'errore di uscite e gradienti rispetto a fp32 sul DC30. Se è di qualche
percento, si chiude qui: l'ESR che cerchiamo è intorno a 0,01.
