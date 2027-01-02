import base64, hashlib, html, io, time
from pathlib import Path
import requests
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

RELEASE = "https://github.com/ujwaltanigundala-stack/orca-marine-detector/releases/download/"
V3 = "ORCA v3 · 628 labels"
V2 = "ORCA v2 · 502 labels"
V1 = "ORCA v1 · 24 groups"
MODELS = {
    V3: ("orca-v3-d168cf6fb659.pt", "d168cf6fb65935e09e442061414c1e027ee75847fe84a829a250aa3343df6140", 628),
    V2: ("best2.zip", "72bab5d5db0b112e168a5821bbd0bffd96fe511f00ffbaa8b440e2d7997b410a", 502),
    V1: ("best.zip", "ff65dbe0d53aa51b81e7077dec7419d0cbd4180c7a99a24d5b1ded36504383e3", 24),
}

# Kaggle ORCA-v3 taxonomy, ordered by checkpoint ID. Group labels stay broad.
V3_NAMES = {
    "Abdopus aculeatus": ("Abdopus aculeatus", "Algae octopus"),
    "Acanthopagrus schlegelii": ("Acanthopagrus schlegelii", "Black sea bream"),
    "Acanthurus leucosternon": ("Acanthurus leucosternon", "Powder blue tang"),
    "Actinopyga mauritiana": ("Actinopyga mauritiana", "Surf redfish sea cucumber"),
    "Adamussium colbecki": ("Adamussium colbecki", "Antarctic scallop"),
    "Aequipecten opercularis": ("Aequipecten opercularis", "Queen scallop"),
    "Alpheus bellulus": ("Alpheus bellulus", "Tiger pistol shrimp"),
    "Amphioctopus marginatus": ("Amphioctopus marginatus", "Coconut octopus"),
    "Amphiprion ocellaris": ("Amphiprion ocellaris", "Ocellaris clownfish"),
    "Apostichopus japonicus": ("Apostichopus japonicus", "Japanese sea cucumber"),
    "Aptenodytes forsteri": ("Aptenodytes forsteri", "Emperor penguin"),
    "Apteronotus albifrons": ("Apteronotus albifrons", "Black ghost knifefish"),
    "Arbacia punctulata": ("Arbacia punctulata", "Atlantic purple sea urchin"),
    "Arctocephalus pusillus": ("Arctocephalus pusillus", "Brown fur seal"),
    "Argopecten irradians": ("Argopecten irradians", "Bay scallop"),
    "Astropyga radiata": ("Astropyga radiata", "Red urchin"),
    "Aurelia aurita": ("Aurelia aurita", "Moon jelly"),
    "Aurelia coerulea": ("Aurelia coerulea", "Asian moon jelly"),
    "Aurelia labiata": ("Aurelia labiata", "Pacific moon jelly"),
    "Balaenoptera acutorostrata": ("Balaenoptera acutorostrata", "Common minke whale"),
    "Balaenoptera musculus": ("Balaenoptera musculus", "Blue whale"),
    "Betta splendens": ("Betta splendens", "Siamese fighting fish"),
    "Bittium reticulatum": ("Bittium reticulatum", "Needle shell"),
    "Bohadschia marmorata": ("Bohadschia marmorata", "Brown sandfish"),
    "Callinectes sapidus": ("Callinectes sapidus", "Atlantic blue crab"),
    "Calliostoma zizyphinum": ("Calliostoma zizyphinum", "Painted top shell"),
    "Callorhinus ursinus": ("Callorhinus ursinus", "Northern fur seal"),
    "Cancer irroratus": ("Cancer irroratus", "Atlantic rock crab"),
    "Cancer pagurus": ("Cancer pagurus", "Edible crab"),
    "Carassius auratus": ("Carassius auratus", "Goldfish"),
    "Carcharhinus amblyrhynchos": ("Carcharhinus amblyrhynchos", "Grey reef shark"),
    "Carcharhinus leucas": ("Carcharhinus leucas", "Bull shark"),
    "Carcharhinus melanopterus": ("Carcharhinus melanopterus", "Blacktip reef shark"),
    "Carcharodon carcharias": ("Carcharodon carcharias", "Great white shark"),
    "Carcinus maenas": ("Carcinus maenas", "European green crab"),
    "Caretta caretta": ("Caretta caretta", "Loggerhead sea turtle"),
    "Caridina multidentata": ("Caridina multidentata", "Amano shrimp"),
    "Carybdea marsupialis": ("Carybdea marsupialis", "Mediterranean box jellyfish"),
    "Cassiopea andromeda": ("Cassiopea andromeda", "Upside-down jellyfish"),
    "Cerithium vulgatum": ("Cerithium vulgatum", "Common cerith"),
    "Cetorhinus maximus": ("Cetorhinus maximus", "Basking shark"),
    "Chaetodon collare": ("Chaetodon collare", "Redtail butterflyfish"),
    "Cheilinus undulatus": ("Cheilinus undulatus", "Humphead wrasse"),
    "Chelmon rostratus": ("Chelmon rostratus", "Copperband butterflyfish"),
    "Chelonia mydas": ("Chelonia mydas", "Green sea turtle"),
    "Chelydra serpentina": ("Chelydra serpentina", "Snapping turtle"),
    "Chicoreus ramosus": ("Chicoreus ramosus", "Branched murex"),
    "Chionoecetes opilio": ("Chionoecetes opilio", "Snow crab"),
    "Chlamys islandica": ("Chlamys islandica", "Iceland scallop"),
    "Chrysaora fuscescens": ("Chrysaora fuscescens", "Pacific sea nettle"),
    "Chrysaora melanaster": ("Chrysaora melanaster", "Northern sea nettle"),
    "Comaster schlegelii": ("Comaster schlegelii", "Schlegel's feather star"),
    "Conomurex luhuanus": ("Conomurex luhuanus", "Strawberry conch"),
    "Conus marmoreus": ("Conus marmoreus", "Marbled cone"),
    "Corydoras aeneus": ("Corydoras aeneus", "Bronze corydoras"),
    "Coryphaena hippurus": ("Coryphaena hippurus", "Mahi-mahi"),
    "Cotylorhiza tuberculata": ("Cotylorhiza tuberculata", "Mediterranean jellyfish"),
    "Crassostrea gigas": ("Crassostrea gigas", "Pacific oyster"),
    "Crassostrea sikamea": ("Crassostrea sikamea", "Kumamoto oyster"),
    "Cucumaria frondosa": ("Cucumaria frondosa", "Orange-footed sea cucumber"),
    "Cyanea capillata": ("Cyanea capillata", "Lion's mane jellyfish"),
    "Cyanea lamarckii": ("Cyanea lamarckii", "Blue jellyfish"),
    "Cymbiola vespertilio": ("Cymbiola vespertilio", "Bat volute"),
    "Cypraea annulus": ("Cypraea annulus", "Gold ring cowrie"),
    "Cypraea aurantium": ("Cypraea aurantium", "Golden cowrie"),
    "Cypraea caurica": ("Cypraea caurica", "Thick-edged cowrie"),
    "Cypraea cribraria": ("Cypraea cribraria", "Sieve cowrie"),
    "Cypraea erosa": ("Cypraea erosa", "Eroded cowrie"),
    "Cypraea histrio": ("Cypraea histrio", "Harlequin cowrie"),
    "Cypraea mappa": ("Cypraea mappa", "Map cowrie"),
    "Cypraea moneta": ("Cypraea moneta", "Money cowrie"),
    "Cypraea onyx": ("Cypraea onyx", "Onyx cowrie"),
    "Cypraea pantherina": ("Cypraea pantherina", "Panther cowrie"),
    "Cypraea talpa": ("Cypraea talpa", "Mole cowrie"),
    "Cypraea tigris": ("Cypraea tigris", "Tiger cowrie"),
    "Cypraea vitellus": ("Cypraea vitellus", "Calf cowrie"),
    "Cypraea zebra": ("Cypraea zebra", "Zebra cowrie"),
    "Cyprinus carpio": ("Cyprinus carpio", "Common carp"),
    "Delphinapterus leucas": ("Delphinapterus leucas", "Beluga whale"),
    "Delphinus delphis": ("Delphinus delphis", "Common dolphin"),
    "Dermochelys coriacea": ("Dermochelys coriacea", "Leatherback sea turtle"),
    "Diadema antillarum": ("Diadema antillarum", "Long-spined sea urchin"),
    "Doryteuthis opalescens": ("Doryteuthis opalescens", "California market squid"),
    "Dosidicus gigas": ("Dosidicus gigas", "Humboldt squid"),
    "Drymonema dalmatinum": ("Drymonema dalmatinum", "Jellyfish (group)"),
    "Echidna nebulosa": ("Echidna nebulosa", "Snowflake moray"),
    "Echinometra mathaei": ("Echinometra mathaei", "Burrowing urchin"),
    "Echinus esculentus": ("Echinus esculentus", "European edible sea urchin"),
    "Emys orbicularis": ("Emys orbicularis", "European pond turtle"),
    "Enteroctopus dofleini": ("Enteroctopus dofleini", "Giant Pacific octopus"),
    "Epinephelus marginatus": ("Epinephelus marginatus", "Dusky grouper"),
    "Epitonium clathrus": ("Epitonium clathrus", "Common wentletrap"),
    "Epitonium scalare": ("Epitonium scalare", "Precious wentletrap"),
    "Eretmochelys imbricata": ("Eretmochelys imbricata", "Hawksbill sea turtle"),
    "Erignathus barbatus": ("Erignathus barbatus", "Bearded seal"),
    "Eriocheir sinensis": ("Eriocheir sinensis", "Chinese mitten crab"),
    "Esox lucius": ("Esox lucius", "Northern pike"),
    "Euchelus asper": ("Euchelus asper", "Sea snail or slug (group)"),
    "Eudyptes chrysolophus": ("Eudyptes chrysolophus", "Macaroni penguin"),
    "Eudyptes robustus": ("Eudyptes robustus", "Snares penguin"),
    "Eudyptes schlegeli": ("Eudyptes schlegeli", "Royal penguin"),
    "Eudyptula minor": ("Eudyptula minor", "Little penguin"),
    "Eumetopias jubatus": ("Eumetopias jubatus", "Steller sea lion"),
    "Fusinus colus": ("Fusinus colus", "Long spindle shell"),
    "Gadus morhua": ("Gadus morhua", "Atlantic cod"),
    "Galeocerdo cuvier": ("Galeocerdo cuvier", "Tiger shark"),
    "Gonatus fabricii": ("Gonatus fabricii", "Boreoatlantic armhook squid"),
    "Grampus griseus": ("Grampus griseus", "Risso's dolphin"),
    "Group: abalone": ("Abalone (group)", "Abalone"),
    "Group: aeolid nudibranchs": ("Aeolid nudibranchs (group)", "Aeolid nudibranchs"),
    "Group: african lungfish": ("African lungfish (group)", "African lungfish"),
    "Group: african pompano": ("African pompano (group)", "African pompano"),
    "Group: albacore": ("Albacore (group)", "Albacore"),
    "Group: alligator gar": ("Alligator gar (group)", "Alligator gar"),
    "Group: amberjack": ("Amberjack (group)", "Amberjack"),
    "Group: american lobster": ("American lobster (group)", "American lobster"),
    "Group: amphiprioninae": ("Amphiprioninae (group)", "Amphiprioninae"),
    "Group: anchovy": ("Anchovy (group)", "Anchovy"),
    "Group: anemone": ("Anemone (group)", "Anemone"),
    "Group: anemone hermit crab": ("Anemone hermit crab (group)", "Anemone hermit crab"),
    "Group: anemone shrimp": ("Anemone shrimp (group)", "Anemone shrimp"),
    "Group: anemonefish": ("Anemonefish (group)", "Anemonefish"),
    "Group: angelfish": ("Angelfish (group)", "Angelfish"),
    "Group: angelshark": ("Angelshark (group)", "Angelshark"),
    "Group: anglerfish": ("Anglerfish (group)", "Anglerfish"),
    "Group: antarctic toothfish": ("Antarctic toothfish (group)", "Antarctic toothfish"),
    "Group: arrow crab": ("Arrow crab (group)", "Arrow crab"),
    "Group: atlantic triton": ("Atlantic triton (group)", "Atlantic triton"),
    "Group: australian lungfish": ("Australian lungfish (group)", "Australian lungfish"),
    "Group: bamboo shark": ("Bamboo shark (group)", "Bamboo shark"),
    "Group: banded sea krait": ("Banded sea krait (group)", "Banded sea krait"),
    "Group: banggai cardinalfish": ("Banggai cardinalfish (group)", "Banggai cardinalfish"),
    "Group: bare tailed goatfish": ("Bare tailed goatfish (group)", "Bare tailed goatfish"),
    "Group: barnacle": ("Barnacle (group)", "Barnacle"),
    "Group: barracuda": ("Barracuda (group)", "Barracuda"),
    "Group: barramundi cod": ("Barramundi cod (group)", "Barramundi cod"),
    "Group: barred-fin moray": ("Barred-fin moray (group)", "Barred-fin moray"),
    "Group: barrel sponge": ("Barrel sponge (group)", "Barrel sponge"),
    "Group: barreleye": ("Barreleye (group)", "Barreleye"),
    "Group: basket star": ("Basket star (group)", "Basket star"),
    "Group: bass": ("Bass (group)", "Bass"),
    "Group: basslet": ("Basslet (group)", "Basslet"),
    "Group: batfish": ("Batfish (group)", "Batfish"),
    "Group: bearded scorpionfish": ("Bearded scorpionfish (group)", "Bearded scorpionfish"),
    "Group: bichir": ("Bichir (group)", "Bichir"),
    "Group: bicolor cleaner wrasse": ("Bicolor cleaner wrasse (group)", "Bicolor cleaner wrasse"),
    "Group: bigeye": ("Bigeye (group)", "Bigeye"),
    "Group: bighead gurnard": ("Bighead gurnard (group)", "Bighead gurnard"),
    "Group: black dragonfish": ("Black dragonfish (group)", "Black dragonfish"),
    "Group: black marlin": ("Black marlin (group)", "Black marlin"),
    "Group: black rock shark": ("Black rock shark (group)", "Black rock shark"),
    "Group: black sea bass": ("Black sea bass (group)", "Black sea bass"),
    "Group: black swallower": ("Black swallower (group)", "Black swallower"),
    "Group: black-blotched porcupinefish": ("Black-blotched porcupinefish (group)", "Black-blotched porcupinefish"),
    "Group: blacknose shark": ("Blacknose shark (group)", "Blacknose shark"),
    "Group: blackspotted puffer": ("Blackspotted puffer (group)", "Blackspotted puffer"),
    "Group: blacktip grouper": ("Blacktip grouper (group)", "Blacktip grouper"),
    "Group: blanket octopus": ("Blanket octopus (group)", "Blanket octopus"),
    "Group: blenny": ("Blenny (group)", "Blenny"),
    "Group: blue crab": ("Blue crab (group)", "Blue crab"),
    "Group: blue land crab": ("Blue land crab (group)", "Blue land crab"),
    "Group: blue marlin": ("Blue marlin (group)", "Blue marlin"),
    "Group: blue ring angelfish": ("Blue ring angelfish (group)", "Blue ring angelfish"),
    "Group: blue tang surgeonfish": ("Blue tang surgeonfish (group)", "Blue tang surgeonfish"),
    "Group: blue triggerfish": ("Blue triggerfish (group)", "Blue triggerfish"),
    "Group: blue whiting": ("Blue whiting (group)", "Blue whiting"),
    "Group: blue-ringed octopus": ("Blue-ringed octopus (group)", "Blue-ringed octopus"),
    "Group: bluefin trevally": ("Bluefin trevally (group)", "Bluefin trevally"),
    "Group: bluefin tuna": ("Bluefin tuna (group)", "Bluefin tuna"),
    "Group: bluegill": ("Bluegill (group)", "Bluegill"),
    "Group: bluespotted cornetfish": ("Bluespotted cornetfish (group)", "Bluespotted cornetfish"),
    "Group: bluespotted ribbontail ray": ("Bluespotted ribbontail ray (group)", "Bluespotted ribbontail ray"),
    "Group: bluestreak cleaner wrasse": ("Bluestreak cleaner wrasse (group)", "Bluestreak cleaner wrasse"),
    "Group: bobtail squid": ("Bobtail squid (group)", "Bobtail squid"),
    "Group: bonito tuna": ("Bonito tuna (group)", "Bonito tuna"),
    "Group: bottlenose dolphin": ("Bottlenose dolphin (group)", "Bottlenose dolphin"),
    "Group: bowfin": ("Bowfin (group)", "Bowfin"),
    "Group: box jellyfish": ("Box jellyfish (group)", "Box jellyfish"),
    "Group: boxfish": ("Boxfish (group)", "Boxfish"),
    "Group: brain coral": ("Brain coral (group)", "Brain coral"),
    "Group: brittle star": ("Brittle star (group)", "Brittle star"),
    "Group: bryozoa": ("Bryozoa (group)", "Bryozoa"),
    "Group: bubble coral": ("Bubble coral (group)", "Bubble coral"),
    "Group: bubble tip anemone": ("Bubble tip anemone (group)", "Bubble tip anemone"),
    "Group: bullhead": ("Bullhead (group)", "Bullhead"),
    "Group: butterflyfish": ("Butterflyfish (group)", "Butterflyfish"),
    "Group: cardinalfish": ("Cardinalfish (group)", "Cardinalfish"),
    "Group: cardisoma crab": ("Cardisoma crab (group)", "Cardisoma crab"),
    "Group: carp": ("Carp (group)", "Carp"),
    "Group: carpet anemone": ("Carpet anemone (group)", "Carpet anemone"),
    "Group: carpet shark": ("Carpet shark (group)", "Carpet shark"),
    "Group: catfish": ("Catfish (group)", "Catfish"),
    "Group: chambered nautilus": ("Chambered nautilus (group)", "Chambered nautilus"),
    "Group: cheeklined wrasse": ("Cheeklined wrasse (group)", "Cheeklined wrasse"),
    "Group: chimaera": ("Chimaera (group)", "Chimaera"),
    "Group: christmas tree worm": ("Christmas tree worm (group)", "Christmas tree worm"),
    "Group: chromis": ("Chromis (group)", "Chromis"),
    "Group: clam": ("Clam (group)", "Clam"),
    "Group: clark's anemonefish": ("Clark's anemonefish (group)", "Clark's anemonefish"),
    "Group: cleaner shrimp": ("Cleaner shrimp (group)", "Cleaner shrimp"),
    "Group: cleaner wrasse": ("Cleaner wrasse (group)", "Cleaner wrasse"),
    "Group: clown anemonefish": ("Clown anemonefish (group)", "Clown anemonefish"),
    "Group: clown frogfish": ("Clown frogfish (group)", "Clown frogfish"),
    "Group: clown triggerfish": ("Clown triggerfish (group)", "Clown triggerfish"),
    "Group: clown wrasse": ("Clown wrasse (group)", "Clown wrasse"),
    "Group: clownfish": ("Clownfish (group)", "Clownfish"),
    "Group: cobia": ("Cobia (group)", "Cobia"),
    "Group: coconut crab": ("Coconut crab (group)", "Coconut crab"),
    "Group: cod": ("Cod (group)", "Cod"),
    "Group: coelacanth": ("Coelacanth (group)", "Coelacanth"),
    "Group: comb jelly": ("Comb jelly (group)", "Comb jelly"),
    "Group: conch": ("Conch (group)", "Conch"),
    "Group: concholepa": ("Concholepa (group)", "Concholepa"),
    "Group: conge": ("Conge (group)", "Conge"),
    "Group: conger eel": ("Conger eel (group)", "Conger eel"),
    "Group: cookiecutter shark": ("Cookiecutter shark (group)", "Cookiecutter shark"),
    "Group: coral": ("Coral (group)", "Coral"),
    "Group: coral banded shrimp": ("Coral banded shrimp (group)", "Coral banded shrimp"),
    "Group: coral grouper": ("Coral grouper (group)", "Coral grouper"),
    "Group: coral reef": ("Coral reef (group)", "Coral reef"),
    "Group: coral reef shrimp": ("Coral reef shrimp (group)", "Coral reef shrimp"),
    "Group: cornetfish": ("Cornetfish (group)", "Cornetfish"),
    "Group: cownose ray": ("Cownose ray (group)", "Cownose ray"),
    "Group: crab": ("Brachyura", "Crab"),
    "Group: crappie": ("Crappie (group)", "Crappie"),
    "Group: crinoid": ("Crinoid (group)", "Crinoid"),
    "Group: croaker": ("Croaker (group)", "Croaker"),
    "Group: crown-of-thorns starfish": ("Crown-of-thorns starfish (group)", "Crown-of-thorns starfish"),
    "Group: crustaceans": ("Crustaceans (group)", "Crustaceans"),
    "Group: crystal jellyfish": ("Crystal jellyfish (group)", "Crystal jellyfish"),
    "Group: cushion star": ("Cushion star (group)", "Cushion star"),
    "Group: cusk": ("Cusk (group)", "Cusk"),
    "Group: cuttlefish": ("Cuttlefish (group)", "Cuttlefish"),
    "Group: damsel fish": ("Damsel fish (group)", "Damsel fish"),
    "Group: decorator crab": ("Decorator crab (group)", "Decorator crab"),
    "Group: deep-sea dragonfish": ("Deep-sea dragonfish (group)", "Deep-sea dragonfish"),
    "Group: dendronephthya": ("Dendronephthya (group)", "Dendronephthya"),
    "Group: devil ray": ("Devil ray (group)", "Devil ray"),
    "Group: devil scorpionfish": ("Devil scorpionfish (group)", "Devil scorpionfish"),
    "Group: dogfish": ("Dogfish (group)", "Dogfish"),
    "Group: dolphin": ("Dolphin (group)", "Dolphin"),
    "Group: dottyback": ("Dottyback (group)", "Dottyback"),
    "Group: dragonet": ("Dragonet (group)", "Dragonet"),
    "Group: dragonfish": ("Dragonfish (group)", "Dragonfish"),
    "Group: drumfish": ("Drumfish (group)", "Drumfish"),
    "Group: dugong": ("Dugong (group)", "Dugong"),
    "Group: dungeness crab": ("Dungeness crab (group)", "Dungeness crab"),
    "Group: durban hinge-beak shrimp": ("Durban hinge-beak shrimp (group)", "Durban hinge-beak shrimp"),
    "Group: eagle ray": ("Eagle ray (group)", "Eagle ray"),
    "Group: eel": ("Eel (group)", "Eel"),
    "Group: eggs": ("Eggs (group)", "Eggs"),
    "Group: electric eel": ("Electric eel (group)", "Electric eel"),
    "Group: electric ray": ("Electric ray (group)", "Electric ray"),
    "Group: elephant ear sponge": ("Elephant ear sponge (group)", "Elephant ear sponge"),
    "Group: elephant fish": ("Elephant fish (group)", "Elephant fish"),
    "Group: ember parrotfish": ("Ember parrotfish (group)", "Ember parrotfish"),
    "Group: emperor fish": ("Emperor fish (group)", "Emperor fish"),
    "Group: encrusting sponge": ("Encrusting sponge (group)", "Encrusting sponge"),
    "Group: fan worm": ("Fan worm (group)", "Fan worm"),
    "Group: fangtooth fish": ("Fangtooth fish (group)", "Fangtooth fish"),
    "Group: feather duster worm": ("Feather duster worm (group)", "Feather duster worm"),
    "Group: feather star": ("Feather star (group)", "Feather star"),
    "Group: fiddler crab": ("Fiddler crab (group)", "Fiddler crab"),
    "Group: filefish": ("Filefish (group)", "Filefish"),
    "Group: fimbriated moray": ("Fimbriated moray (group)", "Fimbriated moray"),
    "Group: fire coral": ("Fire coral (group)", "Fire coral"),
    "Group: firefish": ("Firefish (group)", "Firefish"),
    "Group: firefly squid": ("Firefly squid (group)", "Firefly squid"),
    "Group: fireworm": ("Fireworm (group)", "Fireworm"),
    "Group: fish": ("Fish (group)", "Fish"),
    "Group: flame scallop": ("Flame scallop (group)", "Flame scallop"),
    "Group: flashlight fish": ("Flashlight fish (group)", "Flashlight fish"),
    "Group: flat needlefish": ("Flat needlefish (group)", "Flat needlefish"),
    "Group: flatfish": ("Flatfish (group)", "Flatfish"),
    "Group: flathead": ("Flathead (group)", "Flathead"),
    "Group: flatworm": ("Flatworm (group)", "Flatworm"),
    "Group: flounder": ("Flounder (group)", "Flounder"),
    "Group: freshwater mussel": ("Freshwater mussel (group)", "Freshwater mussel"),
    "Group: frilled shark": ("Frilled shark (group)", "Frilled shark"),
    "Group: frogfish": ("Frogfish (group)", "Frogfish"),
    "Group: fur seal": ("Fur seal (group)", "Fur seal"),
    "Group: giant manta ray": ("Giant manta ray (group)", "Giant manta ray"),
    "Group: giant trevally": ("Giant trevally (group)", "Giant trevally"),
    "Group: goatfish": ("Goatfish (group)", "Goatfish"),
    "Group: goby": ("Goby (group)", "Goby"),
    "Group: gorgonian coral": ("Gorgonian coral (group)", "Gorgonian coral"),
    "Group: great barracuda": ("Great barracuda (group)", "Great barracuda"),
    "Group: grouper": ("Grouper (group)", "Grouper"),
    "Group: gudgeon": ("Gudgeon (group)", "Gudgeon"),
    "Group: guillemot": ("Guillemot (group)", "Guillemot"),
    "Group: guitarfish": ("Guitarfish (group)", "Guitarfish"),
    "Group: gulper eel": ("Gulper eel (group)", "Gulper eel"),
    "Group: gulper shark": ("Gulper shark (group)", "Gulper shark"),
    "Group: gurnard": ("Gurnard (group)", "Gurnard"),
    "Group: hagfish": ("Hagfish (group)", "Hagfish"),
    "Group: hake": ("Hake (group)", "Hake"),
    "Group: halfmoon": ("Halfmoon (group)", "Halfmoon"),
    "Group: halibut": ("Halibut (group)", "Halibut"),
    "Group: hammerhead shark": ("Hammerhead shark (group)", "Hammerhead shark"),
    "Group: handfish": ("Handfish (group)", "Handfish"),
    "Group: harlequin shrimp": ("Harlequin shrimp (group)", "Harlequin shrimp"),
    "Group: hatchetfish": ("Hatchetfish (group)", "Hatchetfish"),
    "Group: hawkfish": ("Hawkfish (group)", "Hawkfish"),
    "Group: hermit crab": ("Hermit crab (group)", "Hermit crab"),
    "Group: honeycomb morays": ("Honeycomb morays (group)", "Honeycomb morays"),
    "Group: horn-nosed boxfish": ("Horn-nosed boxfish (group)", "Horn-nosed boxfish"),
    "Group: horned bannerfish": ("Horned bannerfish (group)", "Horned bannerfish"),
    "Group: horrid elbow crab": ("Horrid elbow crab (group)", "Horrid elbow crab"),
    "Group: indian ocean oriental sweetlips": ("Indian ocean oriental sweetlips (group)", "Indian ocean oriental sweetlips"),
    "Group: indo-pacific sergeant": ("Indo-pacific sergeant (group)", "Indo-pacific sergeant"),
    "Group: jellyfish": ("Jellyfish (group)", "Jellyfish"),
    "Group: john dory": ("John dory (group)", "John dory"),
    "Group: kingfish": ("Kingfish (group)", "Kingfish"),
    "Group: koi fish": ("Koi fish (group)", "Koi fish"),
    "Group: lampfish": ("Lampfish (group)", "Lampfish"),
    "Group: lamprey": ("Lamprey (group)", "Lamprey"),
    "Group: lantern fish": ("Lantern fish (group)", "Lantern fish"),
    "Group: lantern shark": ("Lantern shark (group)", "Lantern shark"),
    "Group: largemouth bass": ("Largemouth bass (group)", "Largemouth bass"),
    "Group: leafy sea dragon": ("Leafy sea dragon (group)", "Leafy sea dragon"),
    "Group: lemon shark": ("Lemon shark (group)", "Lemon shark"),
    "Group: leopard shark": ("Leopard shark (group)", "Leopard shark"),
    "Group: lionfish": ("Lionfish (group)", "Lionfish"),
    "Group: little tunny": ("Little tunny (group)", "Little tunny"),
    "Group: lizardfish": ("Lizardfish (group)", "Lizardfish"),
    "Group: lobster": ("Lobster (group)", "Lobster"),
    "Group: long-finned pike": ("Long-finned pike (group)", "Long-finned pike"),
    "Group: longfin eel": ("Longfin eel (group)", "Longfin eel"),
    "Group: longlegged spiny lobster": ("Longlegged spiny lobster (group)", "Longlegged spiny lobster"),
    "Group: longnose batfish": ("Longnose batfish (group)", "Longnose batfish"),
    "Group: loosejaw": ("Loosejaw (group)", "Loosejaw"),
    "Group: mackerel shark": ("Mackerel shark (group)", "Mackerel shark"),
    "Group: magnificent sea anemone": ("Magnificent sea anemone (group)", "Magnificent sea anemone"),
    "Group: mako shark": ("Mako shark (group)", "Mako shark"),
    "Group: malabar grouper": ("Malabar grouper (group)", "Malabar grouper"),
    "Group: manatee": ("Manatee (group)", "Manatee"),
    "Group: manta ray": ("Manta ray (group)", "Manta ray"),
    "Group: mantis shrimp": ("Mantis shrimp (group)", "Mantis shrimp"),
    "Group: map puffer": ("Map puffer (group)", "Map puffer"),
    "Group: marlin": ("Marlin (group)", "Marlin"),
    "Group: marsh crab": ("Marsh crab (group)", "Marsh crab"),
    "Group: maurolicus": ("Maurolicus (group)", "Maurolicus"),
    "Group: megamouth shark": ("Megamouth shark (group)", "Megamouth shark"),
    "Group: menhaden": ("Menhaden (group)", "Menhaden"),
    "Group: meyer's butterflyfish": ("Meyer's butterflyfish (group)", "Meyer's butterflyfish"),
    "Group: mobula ray": ("Mobula ray (group)", "Mobula ray"),
    "Group: mole crab": ("Mole crab (group)", "Mole crab"),
    "Group: monachu": ("Monachu (group)", "Monachu"),
    "Group: moon jellyfish": ("Moon jellyfish (group)", "Moon jellyfish"),
    "Group: moorish idol": ("Moorish idol (group)", "Moorish idol"),
    "Group: moray eel": ("Moray eel (group)", "Moray eel"),
    "Group: moringa eel": ("Moringa eel (group)", "Moringa eel"),
    "Group: mud crab": ("Mud crab (group)", "Mud crab"),
    "Group: mushroom leather coral": ("Mushroom leather coral (group)", "Mushroom leather coral"),
    "Group: mussel": ("Mussel (group)", "Mussel"),
    "Group: nautilus": ("Nautilus (group)", "Nautilus"),
    "Group: needlefish": ("Needlefish (group)", "Needlefish"),
    "Group: nudibranch": ("Nudibranch (group)", "Nudibranch"),
    "Group: nurse shark": ("Nurse shark (group)", "Nurse shark"),
    "Group: oarfish": ("Oarfish (group)", "Oarfish"),
    "Group: ocean sunfish": ("Ocean sunfish (group)", "Ocean sunfish"),
    "Group: ocellate phyllidia": ("Ocellate phyllidia (group)", "Ocellate phyllidia"),
    "Group: octopus": ("Octopoda", "Octopus"),
    "Group: otter": ("Otter (group)", "Otter"),
    "Group: oyster": ("Oyster (group)", "Oyster"),
    "Group: paddlefish": ("Paddlefish (group)", "Paddlefish"),
    "Group: painted spiny lobster": ("Painted spiny lobster (group)", "Painted spiny lobster"),
    "Group: palechin morays": ("Palechin morays (group)", "Palechin morays"),
    "Group: parrotfish": ("Parrotfish (group)", "Parrotfish"),
    "Group: pederson cleaner shrimp": ("Pederson cleaner shrimp (group)", "Pederson cleaner shrimp"),
    "Group: pegasus sea moth": ("Pegasus sea moth (group)", "Pegasus sea moth"),
    "Group: pencil sea urchin": ("Pencil sea urchin (group)", "Pencil sea urchin"),
    "Group: perch": ("Perch (group)", "Perch"),
    "Group: pike": ("Pike (group)", "Pike"),
    "Group: pilchard": ("Pilchard (group)", "Pilchard"),
    "Group: pink anemone fish": ("Pink anemone fish (group)", "Pink anemone fish"),
    "Group: pinnate batfish": ("Pinnate batfish (group)", "Pinnate batfish"),
    "Group: pipefish": ("Pipefish (group)", "Pipefish"),
    "Group: pistol shrimp": ("Pistol shrimp (group)", "Pistol shrimp"),
    "Group: pizza anemone": ("Pizza anemone (group)", "Pizza anemone"),
    "Group: plaice": ("Plaice (group)", "Plaice"),
    "Group: plankto": ("Plankto (group)", "Plankto"),
    "Group: planospira scalaris": ("Planospira scalaris (group)", "Planospira scalaris"),
    "Group: pleurotomaria": ("Pleurotomaria (group)", "Pleurotomaria"),
    "Group: porcelain crab": ("Porcelain crab (group)", "Porcelain crab"),
    "Group: porcupinefish": ("Porcupinefish (group)", "Porcupinefish"),
    "Group: port jackson shark": ("Port jackson shark (group)", "Port jackson shark"),
    "Group: potato grouper": ("Potato grouper (group)", "Potato grouper"),
    "Group: predatory sharks": ("Predatory sharks (group)", "Predatory sharks"),
    "Group: pufferfish": ("Pufferfish (group)", "Pufferfish"),
    "Group: pumpkinseed sunfish": ("Pumpkinseed sunfish (group)", "Pumpkinseed sunfish"),
    "Group: purple shore crab": ("Purple shore crab (group)", "Purple shore crab"),
    "Group: pygmy seahorse": ("Pygmy seahorse (group)", "Pygmy seahorse"),
    "Group: ray": ("Batoidea", "Ray"),
    "Group: razor clam": ("Razor clam (group)", "Razor clam"),
    "Group: razorfish": ("Razorfish (group)", "Razorfish"),
    "Group: red king crab": ("Red king crab (group)", "Red king crab"),
    "Group: red snapper": ("Red snapper (group)", "Red snapper"),
    "Group: ribbonfish": ("Ribbonfish (group)", "Ribbonfish"),
    "Group: sabellidae": ("Sabellidae (group)", "Sabellidae"),
    "Group: sailfish": ("Sailfish (group)", "Sailfish"),
    "Group: salp": ("Salp (group)", "Salp"),
    "Group: sawshark": ("Sawshark (group)", "Sawshark"),
    "Group: scaleless dragonfish": ("Scaleless dragonfish (group)", "Scaleless dragonfish"),
    "Group: scallop": ("Scallop (group)", "Scallop"),
    "Group: scorpionfish": ("Scorpionfish (group)", "Scorpionfish"),
    "Group: sculpin": ("Sculpin (group)", "Sculpin"),
    "Group: sea anemone": ("Sea anemone (group)", "Sea anemone"),
    "Group: sea bass": ("Sea bass (group)", "Sea bass"),
    "Group: sea cucumber": ("Holothuroidea", "Sea cucumber"),
    "Group: sea fan": ("Sea fan (group)", "Sea fan"),
    "Group: sea grape": ("Sea grape (group)", "Sea grape"),
    "Group: sea hare": ("Sea hare (group)", "Sea hare"),
    "Group: sea lion": ("Sea lion (group)", "Sea lion"),
    "Group: sea nettle": ("Sea nettle (group)", "Sea nettle"),
    "Group: sea slug": ("Sea slug (group)", "Sea slug"),
    "Group: sea snail": ("Sea snail (group)", "Sea snail"),
    "Group: sea snake": ("Sea snake (group)", "Sea snake"),
    "Group: sea spider": ("Sea spider (group)", "Sea spider"),
    "Group: sea turtle": ("Chelonioidea", "Sea turtle"),
    "Group: sea urchin": ("Echinoidea", "Sea urchin"),
    "Group: sea whip": ("Sea whip (group)", "Sea whip"),
    "Group: seadragon": ("Seadragon (group)", "Seadragon"),
    "Group: seagrass": ("Seagrass (group)", "Seagrass"),
    "Group: seagull": ("Seagull (group)", "Seagull"),
    "Group: seahorse": ("Hippocampus", "Seahorse"),
    "Group: seal": ("Seal (group)", "Seal"),
    "Group: searobin": ("Searobin (group)", "Searobin"),
    "Group: seashell": ("Seashell (group)", "Seashell"),
    "Group: seaweed": ("Seaweed (group)", "Seaweed"),
    "Group: sergeant major": ("Sergeant major (group)", "Sergeant major"),
    "Group: serranidae": ("Serranidae (group)", "Serranidae"),
    "Group: sevengill shark": ("Sevengill shark (group)", "Sevengill shark"),
    "Group: shark": ("Selachimorpha", "Shark"),
    "Group: sharksucker": ("Sharksucker (group)", "Sharksucker"),
    "Group: shrimp": ("Shrimp (group)", "Shrimp"),
    "Group: shrimpfish": ("Shrimpfish (group)", "Shrimpfish"),
    "Group: shrimpgoby": ("Shrimpgoby (group)", "Shrimpgoby"),
    "Group: sixgill shark": ("Sixgill shark (group)", "Sixgill shark"),
    "Group: skipjack tuna": ("Skipjack tuna (group)", "Skipjack tuna"),
    "Group: skunk clownfish": ("Skunk clownfish (group)", "Skunk clownfish"),
    "Group: sleeper goby": ("Sleeper goby (group)", "Sleeper goby"),
    "Group: sleeper shark": ("Sleeper shark (group)", "Sleeper shark"),
    "Group: slipper lobster": ("Slipper lobster (group)", "Slipper lobster"),
    "Group: small marine creatures": ("Small marine creatures (group)", "Small marine creatures"),
    "Group: small swimming crab": ("Small swimming crab (group)", "Small swimming crab"),
    "Group: smallmouth bass": ("Smallmouth bass (group)", "Smallmouth bass"),
    "Group: smooth shore crab": ("Smooth shore crab (group)", "Smooth shore crab"),
    "Group: snake eel": ("Snake eel (group)", "Snake eel"),
    "Group: snake pipefish": ("Snake pipefish (group)", "Snake pipefish"),
    "Group: snake-like morays": ("Snake-like morays (group)", "Snake-like morays"),
    "Group: snakehead": ("Snakehead (group)", "Snakehead"),
    "Group: snapper": ("Snapper (group)", "Snapper"),
    "Group: soft coral": ("Soft coral (group)", "Soft coral"),
    "Group: soldierfish": ("Soldierfish (group)", "Soldierfish"),
    "Group: sole": ("Sole (group)", "Sole"),
    "Group: south american lungfish": ("South american lungfish (group)", "South american lungfish"),
    "Group: spaghetti eel": ("Spaghetti eel (group)", "Spaghetti eel"),
    "Group: spider crab": ("Spider crab (group)", "Spider crab"),
    "Group: spiny eel": ("Spiny eel (group)", "Spiny eel"),
    "Group: spiny lobster": ("Spiny lobster (group)", "Spiny lobster"),
    "Group: sponge": ("Sponge (group)", "Sponge"),
    "Group: sponge coral": ("Sponge coral (group)", "Sponge coral"),
    "Group: sponge crab": ("Sponge crab (group)", "Sponge crab"),
    "Group: spot-fin porcupinefish": ("Spot-fin porcupinefish (group)", "Spot-fin porcupinefish"),
    "Group: spotfin lionfish": ("Spotfin lionfish (group)", "Spotfin lionfish"),
    "Group: spotted eagle rays": ("Spotted eagle rays (group)", "Spotted eagle rays"),
    "Group: spotted sharpnose puffer": ("Spotted sharpnose puffer (group)", "Spotted sharpnose puffer"),
    "Group: squat lobster": ("Squat lobster (group)", "Squat lobster"),
    "Group: squid": ("Decapodiformes", "Squid"),
    "Group: squirrelfish": ("Squirrelfish (group)", "Squirrelfish"),
    "Group: staghorn coral": ("Staghorn coral (group)", "Staghorn coral"),
    "Group: starfish": ("Asteroidea", "Starfish"),
    "Group: stargazer fish": ("Stargazer fish (group)", "Stargazer fish"),
    "Group: starry flounder": ("Starry flounder (group)", "Starry flounder"),
    "Group: stingray": ("Stingray (group)", "Stingray"),
    "Group: stone crab": ("Stone crab (group)", "Stone crab"),
    "Group: stonefish": ("Stonefish (group)", "Stonefish"),
    "Group: striped bass": ("Striped bass (group)", "Striped bass"),
    "Group: striped marlin": ("Striped marlin (group)", "Striped marlin"),
    "Group: striped surgeonfish": ("Striped surgeonfish (group)", "Striped surgeonfish"),
    "Group: sturgeon": ("Sturgeon (group)", "Sturgeon"),
    "Group: sunfish": ("Sunfish (group)", "Sunfish"),
    "Group: surgeonfish": ("Surgeonfish (group)", "Surgeonfish"),
    "Group: swell shark": ("Swell shark (group)", "Swell shark"),
    "Group: symbiotic shrimp": ("Symbiotic shrimp (group)", "Symbiotic shrimp"),
    "Group: table coral": ("Table coral (group)", "Table coral"),
    "Group: teira batfish": ("Teira batfish (group)", "Teira batfish"),
    "Group: thresher shark": ("Thresher shark (group)", "Thresher shark"),
    "Group: tiger tail seahorse": ("Tiger tail seahorse (group)", "Tiger tail seahorse"),
    "Group: tilefish": ("Tilefish (group)", "Tilefish"),
    "Group: titan triggerfish": ("Titan triggerfish (group)", "Titan triggerfish"),
    "Group: triggerfish": ("Triggerfish (group)", "Triggerfish"),
    "Group: triplefin": ("Triplefin (group)", "Triplefin"),
    "Group: trumpetfish": ("Trumpetfish (group)", "Trumpetfish"),
    "Group: tube anemone": ("Tube anemone (group)", "Tube anemone"),
    "Group: tube sponge": ("Tube sponge (group)", "Tube sponge"),
    "Group: tube-dwelling anemone": ("Tube-dwelling anemone (group)", "Tube-dwelling anemone"),
    "Group: tuna": ("Tuna (group)", "Tuna"),
    "Group: turbot": ("Turbot (group)", "Turbot"),
    "Group: turtle": ("Testudines", "Turtle"),
    "Group: unicornfish": ("Unicornfish (group)", "Unicornfish"),
    "Group: vampire squid": ("Vampire squid (group)", "Vampire squid"),
    "Group: variable coral crab": ("Variable coral crab (group)", "Variable coral crab"),
    "Group: viperfish": ("Viperfish (group)", "Viperfish"),
    "Group: walleye": ("Walleye (group)", "Walleye"),
    "Group: whale": ("Whale (group)", "Whale"),
    "Group: whelk": ("Whelk (group)", "Whelk"),
    "Group: white marlin": ("White marlin (group)", "White marlin"),
    "Group: whitemouth morays": ("Whitemouth morays (group)", "Whitemouth morays"),
    "Group: whitespotted boxfish": ("Whitespotted boxfish (group)", "Whitespotted boxfish"),
    "Group: whiting": ("Whiting (group)", "Whiting"),
    "Group: winter flounder": ("Winter flounder (group)", "Winter flounder"),
    "Group: wobbegong shark": ("Wobbegong shark (group)", "Wobbegong shark"),
    "Group: wolf eel": ("Wolf eel (group)", "Wolf eel"),
    "Group: wrasse": ("Wrasse (group)", "Wrasse"),
    "Group: yellow boxfish": ("Yellow boxfish (group)", "Yellow boxfish"),
    "Group: yellow mask angelfish": ("Yellow mask angelfish (group)", "Yellow mask angelfish"),
    "Group: yellow mask surgeonfish": ("Yellow mask surgeonfish (group)", "Yellow mask surgeonfish"),
    "Group: yellow-edged moray": ("Yellow-edged moray (group)", "Yellow-edged moray"),
    "Group: yellowmargin triggerfish": ("Yellowmargin triggerfish (group)", "Yellowmargin triggerfish"),
    "Group: zebra crab": ("Zebra crab (group)", "Zebra crab"),
    "Group: zebra moray": ("Zebra moray (group)", "Zebra moray"),
    "Group: zebra shark": ("Zebra shark (group)", "Zebra shark"),
    "Gymnothorax javanicus": ("Gymnothorax javanicus", "Giant moray"),
    "Halichoerus grypus": ("Halichoerus grypus", "Grey seal"),
    "Halocaridina rubra": ("Halocaridina rubra", "Hawaiian red shrimp"),
    "Harpiosquilla harpax": ("Harpiosquilla harpax", "Crustacean (group)"),
    "Heliocidaris tuberculata": ("Heliocidaris tuberculata", "Sea urchin (group)"),
    "Heteroconger hassi": ("Heteroconger hassi", "Spotted garden eel"),
    "Hippocampus abdominalis": ("Hippocampus abdominalis", "Big-belly seahorse"),
    "Hippocampus whitei": ("Hippocampus whitei", "White's seahorse"),
    "Histioteuthis reversa": ("Histioteuthis reversa", "Cephalopod (group)"),
    "Hydrocynus vittatus": ("Hydrocynus vittatus", "African tigerfish"),
    "Hydrurga leptonyx": ("Hydrurga leptonyx", "Leopard seal"),
    "Ictalurus punctatus": ("Ictalurus punctatus", "Channel catfish"),
    "Lagenodelphis hosei": ("Lagenodelphis hosei", "Fraser's dolphin"),
    "Lobodon carcinophagus": ("Lobodon carcinophagus", "Crabeater seal"),
    "Lontra canadensis": ("Lontra canadensis", "North American river otter"),
    "Macrobrachium rosenbergii": ("Macrobrachium rosenbergii", "Giant freshwater prawn"),
    "Maja squinado": ("Maja squinado", "European spider crab"),
    "Megadyptes antipodes": ("Megadyptes antipodes", "Yellow-eyed penguin"),
    "Megaptera novaeangliae": ("Megaptera novaeangliae", "Humpback whale"),
    "Mirounga angustirostris": ("Mirounga angustirostris", "Northern elephant seal"),
    "Mitsukurina owstoni": ("Mitsukurina owstoni", "Goblin shark"),
    "Monodon monoceros": ("Monodon monoceros", "Narwhal"),
    "Mugil cephalus": ("Mugil cephalus", "Flathead grey mullet"),
    "Neophoca cinerea": ("Neophoca cinerea", "Australian sea lion"),
    "Octopus cyanea": ("Octopus cyanea", "Day octopus"),
    "Octopus maorum": ("Octopus maorum", "Maori octopus"),
    "Octopus mimus": ("Octopus mimus", "Chilean octopus"),
    "Octopus tetricus": ("Octopus tetricus", "Gloomy octopus"),
    "Odontodactylus scyllarus": ("Odontodactylus scyllarus", "Peacock mantis shrimp"),
    "Olindias formosa": ("Olindias formosa", "Flower hat jelly"),
    "Oliva porphyria": ("Oliva porphyria", "Tent olive"),
    "Oncorhynchus kisutch": ("Oncorhynchus kisutch", "Coho salmon"),
    "Oncorhynchus mykiss": ("Oncorhynchus mykiss", "Rainbow trout"),
    "Orcinus orca": ("Orcinus orca", "Killer whale"),
    "Oreochromis niloticus": ("Oreochromis niloticus", "Nile tilapia"),
    "Osteoglossum bicirrhosum": ("Osteoglossum bicirrhosum", "Silver arowana"),
    "Ostrea edulis": ("Ostrea edulis", "European flat oyster"),
    "Otaria flavescens": ("Otaria flavescens", "South American sea lion"),
    "Pagophilus groenlandicus": ("Pagophilus groenlandicus", "Harp seal"),
    "Pagrus major": ("Pagrus major", "Red sea bream"),
    "Palinurus delagoae": ("Palinurus delagoae", "Crustacean (group)"),
    "Panulirus argus": ("Panulirus argus", "Caribbean spiny lobster"),
    "Panulirus interruptus": ("Panulirus interruptus", "California spiny lobster"),
    "Panulirus ornatus": ("Panulirus ornatus", "Ornate spiny lobster"),
    "Paracanthurus hepatus": ("Paracanthurus hepatus", "Regal tang"),
    "Parastichopus parvimensis": ("Parastichopus parvimensis", "Warty sea cucumber"),
    "Patinopecten yessoensis": ("Patinopecten yessoensis", "Yesso scallop"),
    "Pearsonothuria graeffei": ("Pearsonothuria graeffei", "Graeffe's sea cucumber"),
    "Pecten maximus": ("Pecten maximus", "Great scallop"),
    "Pelagia noctiluca": ("Pelagia noctiluca", "Mauve stinger"),
    "Perca flavescens": ("Perca flavescens", "Yellow perch"),
    "Physalia physalis": ("Physalia physalis", "Portuguese man o' war"),
    "Physeter macrocephalus": ("Physeter macrocephalus", "Sperm whale"),
    "Plectorhinchus chaetodonoides": ("Plectorhinchus chaetodonoides", "Harlequin sweetlip"),
    "Pomacanthus imperator": ("Pomacanthus imperator", "Emperor angelfish"),
    "Portunus trituberculatus": ("Portunus trituberculatus", "Gazami crab"),
    "Pterois volitans": ("Pterois volitans", "Red lionfish"),
    "Pygoscelis adeliae": ("Pygoscelis adeliae", "Adelie penguin"),
    "Pygoscelis antarcticus": ("Pygoscelis antarcticus", "Chinstrap penguin"),
    "Pygoscelis papua": ("Pygoscelis papua", "Gentoo penguin"),
    "Rhincodon typus": ("Rhincodon typus", "Whale shark"),
    "Rhinomuraena quaesita": ("Rhinomuraena quaesita", "Ribbon eel"),
    "Rhizostoma pulmo": ("Rhizostoma pulmo", "Barrel jellyfish"),
    "Rhopilema esculentum": ("Rhopilema esculentum", "Jellyfish (group)"),
    "Saccostrea cucullata": ("Saccostrea cucullata", "Hooded oyster"),
    "Salmo salar": ("Salmo salar", "Atlantic salmon"),
    "Salvelinus fontinalis": ("Salvelinus fontinalis", "Brook trout"),
    "Sepia latimanus": ("Sepia latimanus", "Broadclub cuttlefish"),
    "Sepia officinalis": ("Sepia officinalis", "Common cuttlefish"),
    "Sepiola atlantica": ("Sepiola atlantica", "Atlantic bobtail squid"),
    "Sepioloidea lineolata": ("Sepioloidea lineolata", "Striped pyjama squid"),
    "Sepioteuthis australis": ("Sepioteuthis australis", "Southern calamari"),
    "Sepioteuthis lessoniana": ("Sepioteuthis lessoniana", "Bigfin reef squid"),
    "Sepioteuthis sepioidea": ("Sepioteuthis sepioidea", "Caribbean reef squid"),
    "Sousa chinensis": ("Sousa chinensis", "Indo-Pacific humpback dolphin"),
    "Spheniscus magellanicus": ("Spheniscus magellanicus", "Magellanic penguin"),
    "Squilla empusa": ("Squilla empusa", "Atlantic mantis shrimp"),
    "Stenella coeruleoalba": ("Stenella coeruleoalba", "Striped dolphin"),
    "Steno bredanensis": ("Steno bredanensis", "Rough-toothed dolphin"),
    "Stichopus chloronotus": ("Stichopus chloronotus", "Greenfish sea cucumber"),
    "Stomolophus meleagris": ("Stomolophus meleagris", "Cannonball jellyfish"),
    "Strombus gigas": ("Strombus gigas", "Queen conch"),
    "Strongylocentrotus franciscanus": ("Strongylocentrotus franciscanus", "Red sea urchin"),
    "Testudo hermanni": ("Testudo hermanni", "Hermann's tortoise"),
    "Thaumoctopus mimicus": ("Thaumoctopus mimicus", "Mimic octopus"),
    "Thelenota ananas": ("Thelenota ananas", "Prickly redfish sea cucumber"),
    "Thenus orientalis": ("Thenus orientalis", "Flathead lobster"),
    "Thunnus albacares": ("Thunnus albacares", "Yellowfin tuna"),
    "Thunnus atlanticus": ("Thunnus atlanticus", "Blackfin tuna"),
    "Thunnus obesus": ("Thunnus obesus", "Bigeye tuna"),
    "Thunnus thynnus": ("Thunnus thynnus", "Atlantic bluefin tuna"),
    "Tonna galea": ("Tonna galea", "Giant tun"),
    "Trachemys scripta elegans": ("Trachemys scripta elegans", "Red-eared slider"),
    "Triaenodon obesus": ("Triaenodon obesus", "Whitetip reef shark"),
    "Turbinella pyrum": ("Turbinella pyrum", "Sacred chank"),
    "Turbo marmoratus": ("Turbo marmoratus", "Green turban snail"),
    "Turritella communis": ("Turritella communis", "Common tower shell"),
    "Uca pugnax": ("Uca pugnax", "Marsh fiddler crab"),
    "Voluta musica": ("Voluta musica", "Music volute"),
    "Xenophora pallidula": ("Xenophora pallidula", "Sea snail or slug (group)"),
    "Xiphias gladius": ("Xiphias gladius", "Swordfish"),
    "Zalophus californianus": ("Zalophus californianus", "California sea lion"),
    "Zebrasoma flavescens": ("Zebrasoma flavescens", "Yellow tang"),
    "Zidona dufresnei": ("Zidona dufresnei", "Sea snail or slug (group)"),
}
V3_BY_ALIAS = {alias.casefold(): pair for name, pair in V3_NAMES.items()
               for alias in (name, *pair) if not name.startswith("Group: ")}

# Scientific -> Common English Name mapping for all 24 ORCA classes
ENGLISH_NAMES = {
    "Teleostei": "Bony Fish",
    "Malacostraca": "Crabs & Lobsters",
    "Elasmobranchii": "Sharks & Rays",
    "Gastropoda": "Sea Snails & Slugs",
    "Actinopterygii": "Ray-Finned Fish",
    "Bivalvia": "Clams & Mussels",
    "Reptilia": "Sea Turtles & Snakes",
    "Hexacorallia": "Hard Corals & Anemones",
    "Aves": "Seabirds",
    "Echinoidea": "Sea Urchins",
    "Octocorallia": "Soft Corals & Sea Fans",
    "Polychaeta": "Marine Bristle Worms",
    "Hydrozoa": "Hydrozoans",
    "Chondrichthyes": "Cartilaginous Fish",
    "Demospongiae": "Sea Sponges",
    "Dipneusti": "Lungfish",
    "Cubozoa": "Box Jellyfish",
    "Hexapoda": "Marine Insects",
    "Ophiuroidea": "Brittle Stars",
    "Coelacanthi": "Coelacanth",
    "Nuda": "Comb Jellies",
    "Petromyzonti": "Lampreys",
    "Ascidiacea": "Sea Squirts",
    "Florideophyceae": "Red Algae",
}

# Disambiguation overrides so Wikipedia always returns the marine biology page
WIKI_OVERRIDES = {
    "Nuda": "Nuda_(ctenophore)",
    "Coelacanthi": "Coelacanth",
}

st.set_page_config(page_title="ORCA Marine Species Detector", page_icon="🐠", layout="wide")
st.title("🐠 ORCA Marine Species Detector (YOLO26m)")
st.caption("Upload any underwater image to detect marine organisms with model labels, reference photos, and live descriptions.")

conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.45, 0.05)

@st.cache_resource
def load_model(version):
    asset, digest, count = MODELS[version]
    # The older .zip assets also contain raw PyTorch checkpoints.
    tag = "v3.0" if version == V3 else "v1.0"
    url = f"{RELEASE}{tag}/{asset}"
    if version == V3:
        url += "?download=1"
    path = Path(asset).with_suffix(".pt")
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        with st.spinner(f"Downloading {version}..."):
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError("Unexpected model checksum")
            temp = path.with_suffix(".part")
            temp.write_bytes(response.content)
            temp.replace(path)
    detector = YOLO(str(path))
    if len(detector.names) != count:
        raise ValueError("Unexpected model label count")
    if version == V3 and [detector.names[i] for i in range(count)] != list(V3_NAMES):
        raise ValueError("Checkpoint and label map disagree")
    return detector

@st.cache_data(ttl=86400)
def fetch_species_info(scientific_name: str):
    """Fetch a live summary, reference photo URL, and Wikipedia link for any marine class."""
    page_title = WIKI_OVERRIDES.get(scientific_name, scientific_name)
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{page_title}"
    try:
        r = requests.get(url, headers={"User-Agent": "ORCA-Marine-Detector/1.0"}, timeout=5)
        if r.status_code == 200:
            data = r.json()
            extract = data.get("extract", "No description available.")
            page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
            # Prefer fast-loading thumbnail, fallback to original image if needed
            ref_img = (
                data.get("thumbnail", {}).get("source")
                or data.get("originalimage", {}).get("source")
                or ""
            )
            return extract, ref_img, page_url
    except Exception:
        pass
    return "Description temporarily unavailable. Check your internet connection.", "", ""

def display_names(version, label):
    if version == V3:
        return V3_NAMES[label]
    if version == V1:
        return label, ENGLISH_NAMES.get(label, label)
    return V3_BY_ALIAS.get(label.casefold(), ("Unresolved", label))


def show_comparison(views):
    # Keep all panels in one grid even when Streamlit stacks native columns.
    panels = []
    for title, photo in views:
        buffer = io.BytesIO()
        photo.save(buffer, format="PNG")
        data = base64.b64encode(buffer.getvalue()).decode("ascii")
        panels.append(
            f'<figure style="margin:0;min-width:0"><figcaption style="white-space:nowrap;'
            f'font-size:clamp(9px,1.35vw,18px);font-weight:600;margin-bottom:6px">'
            f'{html.escape(title)}</figcaption><img alt="{html.escape(title)}" '
            f'style="width:100%;height:auto;display:block" src="data:image/png;base64,{data}"></figure>'
        )
    st.markdown('<div class="orca-comparison" style="display:grid;grid-template-columns:'
                'repeat(3,minmax(0,1fr));gap:1%;align-items:start">' + "".join(panels) + '</div>',
                unsafe_allow_html=True)


versions = [V3, V2, V1]
selected = st.sidebar.selectbox("Detection model", versions)
for version in versions[versions.index(selected):]:
    try:
        model = load_model(version)
        break
    except Exception:
        if version == V1:
            raise
        st.warning(f"{version} could not load. Trying the previous model.")
st.sidebar.caption(f"Active model: {version}")
uploaded_file = st.file_uploader("Upload an underwater image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_w, img_h = image.size

    with st.spinner("Detecting marine species..."):
        t0 = time.perf_counter()
        res = model.predict(source=image, imgsz=640, conf=conf_thresh, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

    orig_names = dict(res.names)
    translations = {idx: display_names(version, name) for idx, name in orig_names.items()}
    # A single prediction supplies both overlays. Keep the original boxes and confidence.
    line_width = max(1, round((img_w + img_h) * 0.001))
    def overlay(index):
        res.names = {k: pair[index] for k, pair in translations.items()}
        try:
            return Image.fromarray(res.plot(line_width=line_width)[:, :, ::-1])
        finally:
            res.names = orig_names

    sci_pil, eng_pil = overlay(0), overlay(1)
    show_comparison([("Original Image", image), ("Scientific Names", sci_pil),
                     ("English Names", eng_pil)])
    st.caption(f"{len(res.boxes)} found · {elapsed_ms:.0f} ms")

    if len(res.boxes) > 0:
        # Group detections by unique species and keep the best crop for each
        species_summary = {}
        rows = []
        for b in res.boxes:
            cls_id = int(b.cls[0])
            sci_name = orig_names[cls_id]
            eng_name = translations[cls_id][1]
            conf = float(b.conf[0])
            x1, y1, x2, y2 = b.xyxy[0].tolist()

            rows.append({
                **({"English Name": eng_name, "Scientific Name": sci_name} if version in (V1, V3) else {"Model Label": sci_name}),
                "Confidence (%)": round(conf * 100, 1),
                "Bounding Box [x1, y1, x2, y2]": str([round(v, 1) for v in (x1, y1, x2, y2)]),
            })

            if sci_name not in species_summary:
                species_summary[sci_name] = {
                    "eng": eng_name,
                    "count": 1,
                    "best_conf": conf,
                    "best_box": (x1, y1, x2, y2),
                }
            else:
                species_summary[sci_name]["count"] += 1
                if conf > species_summary[sci_name]["best_conf"]:
                    species_summary[sci_name]["best_conf"] = conf
                    species_summary[sci_name]["best_box"] = (x1, y1, x2, y2)

        # Dual-Photo Species Cards: Cropped Detection + Bigger Reference Photo + Live Description
        st.divider()
        st.subheader(f"🔎 Identified Marine Species ({len(species_summary)} unique)")

        for sci_name, info in sorted(species_summary.items(), key=lambda x: -x[1]["count"]):
            x1, y1, x2, y2 = info["best_box"]
            pad = 12
            crop = image.crop((
                max(0, int(x1) - pad),
                max(0, int(y1) - pad),
                min(img_w, int(x2) + pad),
                min(img_h, int(y2) + pad),
            ))
            desc, ref_img, wiki_url = fetch_species_info(sci_name)

            c_crop, c_ref, c_txt = st.columns([1, 1.3, 2.5])
            with c_crop:
                st.image(
                    crop,
                    caption=f"Detected Crop ({info['best_conf']*100:.1f}%)",
                    use_container_width=True,
                )
            with c_ref:
                if ref_img:
                    st.image(
                        ref_img,
                        caption=f"Reference: {info['eng']}",
                        use_container_width=True,
                    )
                else:
                    st.info("No reference photo available.")
            with c_txt:
                st.markdown(f"### {info['eng']} *({sci_name})*" if version in (V1, V3) else f"### {sci_name}")
                st.markdown(f"**Detected Count:** {info['count']}  |  **Top Confidence:** {info['best_conf']*100:.1f}%")
                st.write(desc)
                if wiki_url:
                    st.markdown(f"[Read more on Wikipedia ↗]({wiki_url})")
            st.divider()

        # Full Bounding Box Table inside a collapsible expander
        with st.expander(f"📋 View All {len(rows)} Bounding Box Detections"):
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Download button for English-annotated image
        buf = io.BytesIO()
        eng_pil.save(buf, format="PNG")
        st.download_button(
            "⬇️ Download English-Labeled Image",
            buf.getvalue(),
            "orca_detected_english.png",
            "image/png",
        )
    else:
        st.info("No organisms detected at this confidence threshold. Try lowering the slider on the left.")
