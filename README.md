# PENITÊNCIA — Ilha do Desterro · PSX EDITION 🏰🕯️

Soulslike de **horror rural brasileiro** (1913, interior paulista) dentro de um castelo-ilha procedural **low-poly com pipeline de renderização de PlayStation 1** — com **combate soulslike de peso e comprometimento** e **fog denso estilo Silent Hill**.

> *“Em 1913, uma comunidade inteira desapareceu durante uma procissão. Sete anos depois, os sinos voltaram a tocar.”*

| | Modelo PBR original | PSX Edition (v1) | **PENITÊNCIA (atual)** |
|---|---|---|---|
| Triângulos | 506.480 | 19.837 | **30.971** (28 sub-malhas) |
| Texturas | 12 × 1024² PBR | 10 × 32/64 px ≤16 cores | **11 × 32/64 px ≤16 cores (4-bit CLUT)** |
| `.glb` | 60,69 MB | 2,23 MB | **3,52 MB** |
| Render | 1080p + bloom/ACES | 320×240 15-bit + dither | **320×240 4:3 + CRT + 15-bit + dither** |
| Jogo | — | andar + combate básico | **soulslike completo + Fé & Profanação** |

| Orbitar (Dia Claro) | Explorar — Pátio em combate |
|---|---|
| ![](screenshots/01_orbitar_dia.png) | ![](screenshots/02_explorar_patio_combate.png) |
| **Ponte sem distorção (faces subdivididas)** | **Portão ao Pôr do Sol** |
| ![](screenshots/03_ponte_sem_distorcao.png) | ![](screenshots/04_portao_poente.png) |
| **Portão à Noite** | **Chuva (N) — água barrenta** |
| ![](screenshots/05_portao_noite.png) | ![](screenshots/06_chuva_patio.png) |
| **Capela abandonada + canavial** | **Tour Cinemático** |
| ![](screenshots/07_capela_abandonada_canavial.png) | ![](screenshots/08_tour_cinematico.png) |
| **Boot — PENITÊNCIA** | **VOCÊ MORREU** |
| ![](screenshots/09_boot_penitencia.png) | ![](screenshots/10_voce_morreu.png) |

![Texturas PSX](textures_preview.png)

---

## 1. Por que a textura “nadava” na câmera — e como foi corrigido

O GPU do PS1 **não corrige perspectiva** (*affine texture mapping*): os UVs são interpolados linearmente na tela. Numa face gigante (o tabuleiro da ponte era **um único quad de 5,4 × 22 m**), a distorção fica absurda quando a câmera está perto. O conserto é o que os próprios desenvolvedores da época faziam (FAQ da Sony: “divida polígonos grandes”): **subdividir superfícies**.

- `box()` em `generate_model.py` agora gera malhas em grade (`max_edge = 3,6 m`): a ponte virou 7×2 painéis, muralhas/menagem/portaria/capela foram fatiadas em blocos de ~3,6 m, degraus altos idem. O *affine swim* continua existindo (é a assinatura PSX), mas dentro de painéis pequenos, como em Tomb Raider/MGS.
- Custo: 19,8 mil → 27,3 mil tris; depois +3,6 mil com o cenário novo = **30.971 tris**.
- No shader o warp segue ativo (`vUvW = uv * w; uv = vUvW / vW`), o snapping continua na grade 320×240 e não há filtragem/mipmaps.

---

## 2. Pesquisa PS1 (referências)

- **Resolução/cor**: maioria em 320×240; framebuffer 16-bit → **15-bit (32 níveis/canal)** com **dither ordenado 4×4** no GPU.
- **Texturas**: páginas 256×256 em 1 MB de VRAM, **CLUT 4-bit (16 cores)**, na prática 32×32/64×64, **nearest**, **sem mipmaps**.
- **Geometria**: personagens de 300–800 tris (Lara TR1 ≈ 230–540, Leon RE2 ≈ 407, Snake MGS ≈ 690, Cloud overworld ≈ 170); ambientes modulares, flat/Gouraud por vértice, cores por vértice.
- **Defeitos icônicos**: **affine mapping**, **vertex snapping** (sem sub-pixel), sem AA, sem shadow maps (blobs), **fog** para esconder draw distance — elevado a arte em **Silent Hill**.
- Fontes: *PlayStation Architecture* (copetti.org), *psx-spx* (VRAM/CLUT/dither), *romanliutikov.com* (PS1 em Three.js), *david-colson.com* (renderer PS1), *anipixels* (guia PSX), *psxify*, *hawkjames*, contagens de polígonos (polycount / spellfist-3d).

---

## 3. O que há no projeto

### 3.1 `textures.py` — 11 texturas 4-bit (≤16 cores), tileáveis, 32×32 / 64×64
`stone` (64, 16 cores, musgo), `slate`, `rock`, `wood`, `iron`, `pine`, `bark`, `terrain` (detalhe neutro multiplicado por **vertex colors**), `banner` (torre dourada em carmesim), `window` (vitral âmbar emissivo), **`cana`** (folhas de canavial). `python textures.py` regera e recria `textures_preview.png`.

### 3.2 `generate_model.py` — ilha, castelo e cenário rural (30.971 tris, 28 sub-malhas)
- **Ilha** (`ilha_rocha`, `rocha_umida`, `areia_costa`, `relva_planalto`): grade 48×48 com FBM, falésias em degraus, enseada, ravina, platô Y=30; cores por face: estratos, musgo, areia, grama, pátio empedrado, **estrada de terra vermelha** (corredor da escadaria + **anel viário ao redor do platô**).
- **Castelo**: muralhas subdivididas com talude de musgo, blocos salientes, merlões, seteiras, passadiço com mísulas, contrafortes; **6 torres** (10/8 lados) com telhados cônicos, mastros e bandeiras; **torre de menagem** em 3 níveis com cunhais, ameias, saia + pirâmide de ardósia, 3 chaminés, 2 balcões com braseiros, ala oeste, torre de escada, 20 janelas góticas; **portaria** com bastiões, arco de 7 aduelas, portas entreabertas, grade levadiça, 4 tochas; **ponte** em arco + **escadaria reta de 40 degraus** + cais + píer + barco.
- **Vida no pátio**: **capela** com portal, rosácea, 4 vitrais, torre sineira com **sino** e cruzes; **poço** com telhado; barris, caixotes, boneco de treino, rack de armas; **bandeiras** heráldicas penduradas; **2 fogueiras** (praia e pátio) com espada cravada; **2 braseiros na ponte**.
- **Terra rural / PENITÊNCIA**: **canavial** (≈380 touceiras de 3 planos cruzados = 2.280 tris, ondulam no vertex shader), **capela abandonada** (4 pilares, paredes caídas, uma água de telhado, altar com 5 velas, cruz torta, bancos, mato invadindo), **3 altares improvisados** com velas (nó `velas` emissivo, sem virar luz pontual), **cemitério** com lápides e **cruzes tortas de pedra e madeira**, **3 árvores mortas**, **ruína de atalaia**, **5 monólitos**, **carcaça de boi + 2 urubus**, arbustos invadindo cantos de muralha/capela.
- **Rochas** (7 sea stacks + 36 matacões), **vegetação** (120 pinheiros de 23 tris + arbustos, agora 2.300 tris com a invasão), **oceano GLB** estático (840 tris).

### 3.3 `viewer.html` — pipeline PSX + PENITÊNCIA
**Renderização PSX:** framebuffer 320×240 (presets 256×224/384×288), 4:3, upscale nearest com CRT (curvatura, scanlines, croma NTSC, vinheta), **vertex snapping**, **affine UV**, Gouraud por vértice quantizado, **12 luzes pontuais** (4 tochas do portão + 2 braseiros da menagem + 2 fogueiras + 2 braseiros da ponte + 2 dinâmicas: magia/impacto), **15-bit + Bayer 4×4**, fog linear, céu procedural com sol/lua/estrelas/nuvens posterizadas, oceano com ondas analíticas + espuma costeira + transparência por *shore map*, partículas (brasas, fumaça, vagalumes, gaivotas pixeladas), boot BIOS com chime WebAudio, tour cinematográfico, inspetor, drag-and-drop de `.glb`.

**Combate soulslike (peso e comprometimento):**
| Sistema | Implementação |
|---|---|
| **Lock-on + troca de alvo** | `Tab` trava/libera; `T` ou scroll trocam de alvo (melhor ângulo/distância); câmera acompanha, cavaleiro encara o alvo, retículo losango; soft-aim nos ataques |
| **Esquiva direcional + i-frames** | `Espaço` + WASD = rolamento na direção (ou para trás); 0,55 s, i-frames 0,36 s, 21 de vigor; cancela recuperação de ataque, carga e cast; cambalhota real (pivô no quadril) |
| **Stamina condicionada** | não regenera atacando/correndo/rolando/carregando; guarda regenera pouco; atraso de 0,8–1,1 s após gasto; guarda quebrada = stagger |
| **Leve / Pesado / Carregado** | `J`/clique = leve (toque) ou **carregado** (segure ≥0,22 s até 1,07 s; brilho, faíscas, som e texto “CARREGADO”; 1,2×–1,75× dano, mais postura e avanço); `U` = pesado |
| **Parry & Riposte** | `K`/clique direito segura a guarda; janela de parry 0,24 s → faíscas azuis, “PARRY!”, inimigo cambaleia, +18 vigor; golpe em inimigo cambaleante = **RIPOSTE** (72 + 0,7× dano da arma); projétil também pode ser parryado |
| **Poise & stagger** | cada inimigo tem postura (Penitente 36, Rezadeira 22, Romeiro 130); dano de postura por arma; quebra = cambaleio + “POSTURA QUEBRADA”; regenera 14/s após 2,6 s |
| **Backstab** | atacar pelas costas (dot < −0,3, ≤2,35 m, inimigo fora de windup/swing/stagger) = 2,1× dano + 18, cambaleio e “BACKSTAB!”; inimigos usam **cone de visão frontal** e um compasso de **alerta (≈0,46 s)** antes de virar, criando a janela real |
| **Hitstop** | congela a simulação por 0,045–0,13 s conforme arma/golpe (parry 0,1 s, riposte/backstab 0,11–0,13 s) + shake de câmera |
| **Root motion** | cada ataque avança o corpo (lunge 1,5 / 2,3 / 2,6 m; pesado/carregado até 3,4 m) durante a janela ativa, com colisão; inimigos também avançam no golpe |
| **Input buffering** | comandos apertados durante recuperação/roll/cast ficam 0,42 s na fila e disparam na janela válida |
| **Cancelamento controlado** | roll cancela recuperação/carga/cast; guarda cancela recuperação/carga; combo leve encadeia na recuperação (28%+) |
| **Hitbox pela trajetória da arma** | a cada frame ativo o jogo atualiza a pose, lê os pontos reais da lâmina (`matrixWorld` do grupo da arma) e testa cápsulas contra os inimigos; em paralelo um teste de arco varrido por frame garante consistência |
| **Reações direcionais** | empurrão no eixo do golpe, inclinação/rolamento do rig do inimigo na direção do impacto, flash e faíscas; jogador também é empurrado e inclinado |
| **Categorias de arma** | **Foice**, **Facão** e **Marreta** (`G` alterna; modelos, alcance, arco, animação, som e stats próprios) |

| Propriedade | Foice | Facão | Marreta |
|---|---|---|---|
| Dano | 45 | 30 | 85 |
| Stamina | 22 | 14 | 38 |
| Preparação | 0,35 s | 0,20 s | 0,65 s |
| Ataque ativo | 0,18 s | 0,12 s | 0,25 s |
| Recuperação | 0,45 s | 0,30 s | 0,85 s |
| Dano de postura | 25 | 12 | 65 |

**Inimigos:** Penitentes (5 + 2 dormentes que despertam com a Profanação), Rezadeiras (2, à distância com orbes), chefe **O Romeiro Sem Rosto** (210 HP, 130 postura, cruz gigante nas costas, dois golpes, barra de chefe). Barras de vida em billboard, cambaleio, recuo, morte com colapso + sinal/partículas.

**Fé & Profanação (mecânica exclusiva):**
- Cada magia (`Q`, 20 FP, 32 de dano) soma **+9 Profanação**; descansar na fogueira é confissão (−20).
- Efeitos: fog mais fechado e corrupto (lerp para vermelho-terra), céu engolido, mais dessaturação, sol atenuado, luzes/água mais barrentas, **inimigos percebem de mais longe** (+5,5 m a 100), **penitentes extras despertam** (35 e 55), **espantalhos e estátuas trocam de posição quando não estão no campo de visão**, **procissão de peregrinos** passa a rondar o anel viário, **olhos do cavaleiro acendem** por baixo da viseira, sinos tocam mais vezes.

**Horror rural ambiente:** canavial ondulando, capela abandonada, cruzes de madeira tortas, **4 espantalhos** que se teletransportam para pontos alternativos quando você não olha, **3 estátuas** que se movem (Profanação ≥ 25), **procissão distante** (sprites 8×14), **sinos sem ninguém** (parciais inarmônicos com reverb), **velas** emissivas, carcaças, **chuva** (`N`) com streakes chunky 15-bit + som + água barrenta, fogueiras/checkpoint, frascos (3), almas/abates.

**HUD:** barras HP/ST/FP/**FÉ**, arma atual, estado do alvo, almas/abates, barra de chefe, prompt de fogueira, textos de combate (PARRY! / RIPOSTE! / BACKSTAB! / POSTURA QUEBRADA), vinheta de dano, tela **VOCÊ MORREU**.

---

## 4. Arquivos

```
castle-psx/
├── requirements.txt        numpy==2.5.5, Pillow==13.0.0, trimesh==5.2.5
├── textures.py             11 texturas pixel-art 4-bit + atlas de preview
├── generate_model.py       gerador procedural → castle_island.glb (30.971 tris, 3,52 MB)
├── castle_island.glb       glTF 2.0 binário com COLOR_0, emissivos e samplers NEAREST
├── textures_preview.png
├── screenshots/            10 capturas reais do viewer
├── viewer.html             pipeline PSX + PENITÊNCIA (combate, profanação, horror, HUD, áudio)
├── serve.py                servidor local CORS porta 8000 (abre o navegador)
└── README.md
```

## 5. Como rodar (PowerShell)

```powershell
cd C:\Users\Usuario\Documents\3D\castle-psx
python -m pip install -r requirements.txt
python generate_model.py     # ~2,5 s → castle_island.glb (30.971 tris, 3,52 MB)
python serve.py              # http://localhost:8000/viewer.html (abre no navegador)
```

Parâmetros de URL: `?skipboot=1` · `?tod=0|20|40|62|100` · `?res=low|ntsc|hi` · `?crt=0` · `?hud=0` · `?mode=explore` · `?wp=praia|pier|escada|portao|patio` · `?shfog=0` · `?rain=1` · `?fp=1` · `?cam=x,y,z&look=x,y,z`.

## 6. Controles

| Ação | Orbitar | Explorar (PENITÊNCIA) |
|---|---|---|
| `W A S D` / setas | — | Mover (travado no alvo: strafe encarando o inimigo) |
| `Shift` | — | Correr (gasta vigor) |
| `Espaço` | Auto-rotate | **Rolar** na direção do movimento (i-frames) |
| `J` / clique esquerdo | — | **Leve** (toque) / **Carregado** (segure e solte) |
| `U` | — | **Ataque pesado** |
| `K` / clique direito | — | **Guarda**; no timing = **PARRY** |
| `Tab` / `T` / scroll | — | **Travar alvo** / trocar de alvo |
| `G` | — | Trocar arma: Foice → Facão → Marreta |
| `Q` | — | Magia Lança de Alma (+Profanação) |
| `R` | — | Frasco de cura |
| `E` | — | Descansar na fogueira (checkpoint, confissão) |
| `N` | — | Chuva |
| `V` | — | 1ª / 3ª pessoa |
| `O` | Alternar para Explorar | Alternar para Orbitar |
| `C` | Tour cinematográfico | — |
| `X` / `I` / `H` / `P` / `M` / `F` | Wireframe / Inspetor / HUD / Screenshot / Som / Tela cheia | idem |
| `1`–`5` | Noite / Crepúsculo / Amanhecer / Pôr do Sol / Dia Claro | idem |
| `Backspace` / `Esc` | Resetar câmera / fechar | Reiniciar no píer / soltar mouse |

## 7. Verificação realizada

- `python textures.py`: 11 texturas, todas ≤ 16 cores. `python generate_model.py`: 28 sub-malhas, **30.971 tris, 90.841 vértices, 3,52 MB**.
- Chrome headless (Playwright, WebGL2), **0 erros de console/página** em boot, orbitar, tour, explorar, combate, chuva, inspetor, ajuda, snapshot e download.
- Testes automatizados do combate:
  - Tabela de armas exata: Foice 45/22/0,35/0,18/0,45/25 · Facão 30/14/0,20/0,12/0,30/12 · Marreta 85/38/0,65/0,25/0,85/65 (vigor 100 → 78 / 86 / 62).
  - Root motion: avanço medido **2,3 m** no leve da Foice; dano frontal 45 (58→13) e postura 36→11; golpe de costas não acerta.
  - Carregado (1,0 s): 77 dano / 39 postura / 31 vigor; Pesado Marreta: 112 dano / 88 postura; 2º pesado quebra a postura do chefe (130→42→ stagger).
  - **Backstab** mata Penitente de 58 HP; **PARRY** (HP intacto, +18 vigor) → stagger → **RIPOSTE** mata.
  - Buffer encadeou 2º golpe (dir −1, lunged 2,3); **roll** cancelou a recuperação (iframes 0,16 s em 0,1 s).
  - Lock-on: trava (2) → troca (3) → destrava (None). Profanação: 8 → 9 → 10 inimigos vivos; espantalhos se moveram sem serem vistos.
- Capturas conferidas: ponte sem distorção, pátio com combate, canavial + capela abandonada, cemitério, chuva, noite, tour, boot, morte.

## 8. Desempenho

30.971 triângulos, render 320×240, shaders simples e partículas em pool: 60 fps com folga em GPU integrada moderna; “Travar 30 FPS” opcional para o sabor da época. As capturas de teste rodaram em rasterizador software (SwiftShader), por isso exibem ~10–13 FPS.
