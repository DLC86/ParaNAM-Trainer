# Precisione del gradiente MRSTFT in Vulkan contro float64

Misura del 2026-12-19 sul motore Vulkan di `main`, RX 7600.

## Domanda

`mr_fwd.comp` calcola target e predizione in float32 nella stessa FFT complessa (target parte reale, predizione parte
immaginaria). Gli errori di arrotondamento di un segnale possono sporcare i bin deboli dell'altro, che nella parte
logaritmica della loss pesano molto. Quanto è lontano il gradiente da quello in doppia precisione?

## Metodo

- 8 batch da 16 finestre di 8192 campioni, target presi da acquisizioni DC30 (livello mediano -20 dBFS, minimo -68).
- Predizione = target + errore artificiale (rumore filtrato più una copia ritardata del target) a un ESR dato. Non è
  l'uscita di un modello.
- Riferimento: le stesse formule di `paranam/fast_cpu_loss.py`, con tutto in float64 (finestra di Hann float32 per
  tutti). Misura quindi solo l'arrotondamento, non la correttezza delle formule.
- "Residuo": il metodo di `gpugrad` (cpugrad, `mrstft_frame.comp`): spettro del target da FFT in doppia precisione,
  in float32 solo l'FFT di (predizione − target). Emulato con scipy, non con i suoi shader.
- Errore = norma L2 della differenza diviso la norma del riferimento.

## Risultati

Errore del gradiente MRSTFT, mediana dei batch / batch peggiore:

| ESR | Vulkan | CPU float32 (NumPy) | residuo (emulato) |
|---|---|---|---|
| 1 | 0,010% / 0,044% | 0,013% / 0,11% | 0,012% / 0,045% |
| 0,1 | 0,019% / 2,6% | 0,021% / 0,93% | 0,009% / 0,93% |
| 0,01 | 0,006% / 0,059% | 0,011% / 0,051% | 0,003% / 0,020% |
| 0,001 | 0,016% / 0,080% | 0,052% / 0,29% | 0,003% / 0,085% |
| 0,0001 | 0,032% / 0,75% | 0,044% / 0,39% | 0,005% / 0,042% |
| 0,00001 | 0,24% / 1,3% | 0,30% / 1,6% | 0,08% / 1,0% |

Con il target in silenzio digitale l'errore è sotto 1e-7.

- Nell'insieme Vulkan è al livello del float32 su CPU.
- Il metodo del residuo abbassa la mediana (circa da 2 a 7 volte sotto ESR 0,01); il batch peggiore non sempre.
- Vulkan ha qualche finestra isolata molto più lontana: a ESR 0,0001, 6 su 128 oltre l'1% e la peggiore al 52%
  (CPU: 0,09% nella stessa finestra, 0,7% nella sua peggiore). La finestra è forte (-13 dBFS) e il suo gradiente ha norma normale. Il valore si
  ripete identico tra esecuzioni diverse.

## Causa delle finestre anomale: non trovata

- Il massimo della differenza, nella finestra peggiore, è al campione 13 (bordo, zona del reflect padding).
- Un singolo bin vicino alla soglia di 1e-4 in modulo non spiega la differenza.
- La stessa FFT condivisa, emulata in float32 con scipy, non riproduce le anomalie (batch peggiore 0,12% a ESR
  0,0001). L'impacchettamento da solo quindi non basta a spiegarle; restano da guardare FFT e twiddle della shader.

## Cosa farne

Nessuna modifica per ora: errori di questa taglia dovrebbero perdersi nel rumore tra un batch e l'altro (non
verificato con un addestramento).

Se si passa a un solo invio forward → loss → backward (come fa `gpugrad`), valutare insieme:

1. spettri del target calcolati una volta sola (in doppia precisione) e tenuti sulla scheda;
2. FFT in float32 del solo residuo;
3. la loss sulla forma d'onda sulla scheda.

La spectral convergence, che `gpugrad` non calcola, usa norme su tutto il batch. Il guadagno di tempo atteso dal solo
invio unico è limitato: nella traccia del 2026-12-18 la GPU è ferma circa 0,9 ms su un passo di circa 11 ms, dentro
il passo.

Script (fuori dal repo): `vstomp_lavoro/vulkan_a2/mrstft64/` (`check.py`, `worst.py`, `culprit.py`, `packed.py`).
