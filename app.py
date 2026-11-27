import json
from look import CSS2, hero_html
from home import home_html
import numpy as np, gradio as gr, tensorflow as tf

model = tf.keras.models.load_model("tomato_model_v2.keras")
names = json.load(open("data.json"))["names"]
T, BLUR_MIN = 2.0, 60
QR_HTML = "<p>QR code will appear here.</p>"
LANGS = ["English", "हिन्दी", "ଓଡ଼ିଆ"]

NAME = {
 "Tomato_Bacterial_spot": ("Bacterial Spot", "जीवाणु धब्बा रोग (बैक्टीरियल स्पॉट)", "ବ୍ୟାକ୍ଟେରିଆ ଦାଗ ରୋଗ"),
 "Tomato_Early_blight": ("Early Blight", "अगेती झुलसा (अर्ली ब्लाइट)", "ଆଗୁଆ ଝଲସା ରୋଗ (ଆର୍ଲି ବ୍ଲାଇଟ୍)"),
 "Tomato_Late_blight": ("Late Blight", "पछेती झुलसा (लेट ब्लाइट)", "ବିଳମ୍ବିତ ଝଲସା ରୋଗ (ଲେଟ୍ ବ୍ଲାଇଟ୍)"),
 "Tomato_Leaf_Mold": ("Leaf Mold", "पत्ती फफूंद (लीफ मोल्ड)", "ପତ୍ର କବକ ରୋଗ (ଲିଫ୍ ମୋଲ୍ଡ)"),
 "Tomato_Septoria_leaf_spot": ("Septoria Leaf Spot", "सेप्टोरिया पत्ती धब्बा", "ସେପ୍ଟୋରିଆ ପତ୍ର ଦାଗ"),
 "Tomato_Spider_mites_Two_spotted_spider_mite": ("Spider Mites", "लाल मकड़ी (स्पाइडर माइट)", "ମାକଡ଼ସା ଜାତୀୟ ମାଇଟ୍ ପୋକ"),
 "Tomato__Target_Spot": ("Target Spot", "टारगेट स्पॉट (गोलाकार धब्बा)", "ଟାର୍ଗେଟ୍ ଦାଗ (ଗୋଲାକାର ଦାଗ)"),
 "Tomato__Tomato_YellowLeaf__Curl_Virus": ("Yellow Leaf Curl Virus", "पीली पत्ती मरोड़ वायरस", "ହଳଦିଆ ପତ୍ର କୁଞ୍ଚନ ଭାଇରସ୍"),
 "Tomato__Tomato_mosaic_virus": ("Mosaic Virus", "मोज़ेक वायरस", "ମୋଜାଇକ୍ ଭାଇରସ୍"),
 "Tomato_healthy": ("Healthy Leaf", "स्वस्थ पत्ती", "ସୁସ୍ଥ ପତ୍ର"),
}

UI = {
 "what": ("What it is", "यह क्या है", "ଏହା କ'ଣ"),
 "now": ("What to do now", "अभी क्या करें", "ବର୍ତ୍ତମାନ କ'ଣ କରିବେ"),
 "prev": ("How to prevent it", "बचाव कैसे करें", "କିପରି ରୋକିବେ"),
 "conf": ("Confidence", "विश्वास स्तर", "ନିଶ୍ଚିତତା"),
 "urg": ("Urgency", "गंभीरता", "ଜରୁରୀତା"),
 "High": ("High", "उच्च", "ଉଚ୍ଚ"),
 "Medium": ("Medium", "मध्यम", "ମଧ୍ୟମ"),
 "None": ("None", "कोई नहीं", "ନାହିଁ"),
 "safety": ("Spray safety: follow the product label, wear gloves and a mask, and respect the waiting period before harvest.",
            "दवा छिड़कते समय: उत्पाद के लेबल का पालन करें, दस्ताने और मास्क पहनें, और कटाई से पहले प्रतीक्षा अवधि का ध्यान रखें।",
            "ଔଷଧ ସିଞ୍ଚିବା ସମୟରେ: ଲେବଲ୍ ର ନିର୍ଦ୍ଦେଶ ମାନନ୍ତୁ, ଦସ୍ତାନା ଓ ମାସ୍କ ପିନ୍ଧନ୍ତୁ, ଏବଂ ଅମଳ ପୂର୍ବରୁ ଅପେକ୍ଷା ସମୟ ମାନନ୍ତୁ।"),
 "disc": ("AI first-level guidance only. For serious outbreaks, consult an agriculture officer.",
          "यह AI की केवल प्रारंभिक सलाह है। गंभीर प्रकोप में कृषि अधिकारी से संपर्क करें।",
          "ଏହା କେବଳ AI ର ପ୍ରାଥମିକ ପରାମର୍ଶ। ଗୁରୁତର ସ୍ଥିତିରେ କୃଷି ଅଧିକାରୀଙ୍କ ସହ ଯୋଗାଯୋଗ କରନ୍ତୁ।"),
 "ns_t": ("Not sure", "पक्का नहीं कह सकते", "ନିଶ୍ଚିତ ନୁହେଁ"),
 "ns": ("The photo may be unclear or not a tomato leaf. Retake it in daylight, one leaf, close-up.",
        "फोटो साफ़ नहीं है या यह टमाटर की पत्ती नहीं है। दिन की रोशनी में एक पत्ती की नज़दीक से दोबारा फोटो लें।",
        "ଫଟୋ ସ୍ପଷ୍ଟ ନୁହେଁ କିମ୍ବା ଏହା ଟମାଟୋ ପତ୍ର ନୁହେଁ। ଦିନ ଆଲୋକରେ ଗୋଟିଏ ପତ୍ରର ପାଖରୁ ପୁଣି ଫଟୋ ଉଠାନ୍ତୁ।"),
 "closest": ("Closest guess", "सबसे नज़दीकी अनुमान", "ସବୁଠୁ ନିକଟ ଅନୁମାନ"),
 "bl_t": ("Photo too blurry", "फोटो धुंधली है", "ଫଟୋ ଝାପ୍ସା"),
 "bl": ("Hold the phone steady, focus on the leaf, and retake the photo in daylight.",
        "फोन को स्थिर पकड़ें, पत्ती पर फोकस करें और दिन की रोशनी में दोबारा फोटो लें।",
        "ଫୋନ୍ ସ୍ଥିର ଧରନ୍ତୁ, ପତ୍ର ଉପରେ ଫୋକସ୍ କରନ୍ତୁ ଏବଂ ଦିନ ଆଲୋକରେ ପୁଣି ଫଟୋ ଉଠାନ୍ତୁ।"),
 "empty": ("Upload a close-up photo of one tomato leaf and press the Check button.",
           "टमाटर की एक पत्ती की नज़दीक से फोटो डालें और जाँच बटन दबाएँ।",
           "ଗୋଟିଏ ଟମାଟୋ ପତ୍ରର ପାଖରୁ ଫଟୋ ଅପଲୋଡ୍ କରନ୍ତୁ ଏବଂ ଯାଞ୍ଚ ବଟନ୍ ଦବାନ୍ତୁ।"),
 "top": ("Other possibilities", "अन्य संभावनाएँ", "ଅନ୍ୟ ସମ୍ଭାବନା"),
}

ADVICE = {
 "Tomato_Bacterial_spot": ("High",
  ("Small dark, water-soaked spots on leaves and fruit, caused by bacteria.",
   "पत्तियों और फलों पर छोटे, गहरे, पानी जैसे धब्बे। यह जीवाणु (बैक्टीरिया) से फैलता है।",
   "ପତ୍ର ଓ ଫଳରେ ଛୋଟ, ଗାଢ଼, ପାଣି ଭିଜା ଭଳି ଦାଗ। ଏହା ବ୍ୟାକ୍ଟେରିଆ ଦ୍ୱାରା ହୁଏ।"),
  [("Remove badly spotted leaves and bag them. Do not compost.",
    "ज्यादा धब्बे वाली पत्तियाँ तोड़कर थैले में बंद करें। खाद में न डालें।",
    "ବେଶି ଦାଗ ଥିବା ପତ୍ର ତୋଳି ବ୍ୟାଗରେ ବନ୍ଦ କରନ୍ତୁ। କମ୍ପୋଷ୍ଟରେ ପକାନ୍ତୁ ନାହିଁ।"),
   ("Spray a copper-based bactericide as per the label.",
    "लेबल के अनुसार कॉपर आधारित दवा का छिड़काव करें।",
    "ଲେବଲ୍ ଅନୁସାରେ ତମ୍ବା ଆଧାରିତ ଔଷଧ ସିଞ୍ଚନ୍ତୁ।"),
   ("Water at the base of the plant, never over the leaves.",
    "पानी पौधे की जड़ में दें, पत्तियों पर नहीं।",
    "ପାଣି ଗଛ ମୂଳରେ ଦିଅନ୍ତୁ, ପତ୍ର ଉପରେ ନୁହେଁ।")],
  ("Use disease-free seeds, rotate crops for 2 to 3 years, and avoid working in the field when plants are wet.",
   "रोगमुक्त बीज लें, 2-3 साल फसल चक्र अपनाएँ और गीले पौधों में खेत में काम न करें।",
   "ରୋଗମୁକ୍ତ ବିହନ ବ୍ୟବହାର କରନ୍ତୁ, 2-3 ବର୍ଷ ଫସଲ ବଦଳାନ୍ତୁ ଏବଂ ଗଛ ଓଦା ଥିଲେ ଖେତରେ କାମ କରନ୍ତୁ ନାହିଁ।")),
 "Tomato_Early_blight": ("Medium",
  ("Brown spots with ring patterns, starting on the oldest, lowest leaves.",
   "भूरे धब्बे जिनमें छल्ले जैसे घेरे होते हैं। यह सबसे पुरानी, नीचे की पत्तियों से शुरू होता है।",
   "ବାଦାମୀ ଦାଗ, ଭିତରେ ଚକ୍ର ଭଳି ଗାର ଥାଏ। ଏହା ସବୁଠୁ ପୁରୁଣା, ତଳ ପତ୍ରରୁ ଆରମ୍ଭ ହୁଏ।"),
  [("Remove the infected lower leaves.",
    "संक्रमित निचली पत्तियाँ तोड़ दें।",
    "ସଂକ୍ରମିତ ତଳ ପତ୍ରଗୁଡ଼ିକ ତୋଳି ଦିଅନ୍ତୁ।"),
   ("Spray neem oil or a copper fungicide as per the label.",
    "लेबल के अनुसार नीम का तेल या कॉपर फफूंदनाशक छिड़कें।",
    "ଲେବଲ୍ ଅନୁସାରେ ନିମ୍ ତେଲ କିମ୍ବା ତମ୍ବା ଆଧାରିତ କବକନାଶକ ସିଞ୍ଚନ୍ତୁ।"),
   ("Mulch the soil so water does not splash spores onto leaves.",
    "मिट्टी पर मल्चिंग करें ताकि पानी के छींटों से रोग के बीजाणु पत्तियों पर न पहुँचें।",
    "ମାଟି ଉପରେ ମଲଚିଂ କରନ୍ତୁ, ଯେପରି ପାଣି ଛିଟିକା ଦ୍ୱାରା ରୋଗର ଜୀବାଣୁ ପତ୍ରରେ ନ ପହଞ୍ଚିବ।")],
  ("Rotate crops, stake plants for airflow, and water at the base.",
   "फसल चक्र अपनाएँ, पौधों को सहारा देकर हवा का आवागमन बनाए रखें और जड़ में पानी दें।",
   "ଫସଲ ବଦଳାନ୍ତୁ, ଗଛକୁ ଖୁଣ୍ଟରେ ବାନ୍ଧି ପବନ ଚଳାଚଳ ରଖନ୍ତୁ ଏବଂ ମୂଳରେ ପାଣି ଦିଅନ୍ତୁ।")),
 "Tomato_Late_blight": ("High",
  ("Dark, greasy patches on leaves, often with white fuzz underneath. It can destroy a crop within days in cool, wet weather.",
   "पत्तियों पर गहरे, तैलीय धब्बे, अक्सर नीचे सफेद रोएँ। ठंडे, नम मौसम में यह कुछ ही दिनों में पूरी फसल बर्बाद कर सकता है।",
   "ପତ୍ରରେ ଗାଢ଼, ତେଲିଆ ଦାଗ, ପ୍ରାୟତଃ ତଳପଟେ ଧଳା ରୁମ ଭଳି ଆବରଣ। ଥଣ୍ଡା, ଓଦା ପାଗରେ ଏହା କିଛି ଦିନ ମଧ୍ୟରେ ପୂରା ଫସଲ ନଷ୍ଟ କରିପାରେ।"),
  [("Remove and destroy infected plants away from the field. Do not compost.",
    "संक्रमित पौधों को उखाड़कर खेत से दूर नष्ट करें। खाद में न डालें।",
    "ସଂକ୍ରମିତ ଗଛ ଉପାଡ଼ି ଖେତଠାରୁ ଦୂରରେ ନଷ୍ଟ କରନ୍ତୁ। କମ୍ପୋଷ୍ଟରେ ପକାନ୍ତୁ ନାହିଁ।"),
   ("Spray copper fungicide on nearby healthy plants early, as per the label.",
    "आसपास के स्वस्थ पौधों पर जल्दी ही लेबल के अनुसार कॉपर फफूंदनाशक छिड़कें।",
    "ପାଖ ସୁସ୍ଥ ଗଛରେ ଶୀଘ୍ର ଲେବଲ୍ ଅନୁସାରେ ତମ୍ବା ଆଧାରିତ କବକନାଶକ ସିଞ୍ଚନ୍ତୁ।"),
   ("Contact your local agriculture officer quickly.",
    "तुरंत अपने स्थानीय कृषि अधिकारी से संपर्क करें।",
    "ତୁରନ୍ତ ସ୍ଥାନୀୟ କୃଷି ଅଧିକାରୀଙ୍କ ସହ ଯୋଗାଯୋଗ କରନ୍ତୁ।")],
  ("Avoid overhead watering, keep plants well spaced, and inspect plants after rain.",
   "ऊपर से पानी न दें, पौधों के बीच उचित दूरी रखें और बारिश के बाद पौधों की जाँच करें।",
   "ଉପରୁ ପାଣି ଦିଅନ୍ତୁ ନାହିଁ, ଗଛ ମଧ୍ୟରେ ଯଥେଷ୍ଟ ଦୂରତା ରଖନ୍ତୁ ଏବଂ ବର୍ଷା ପରେ ଗଛ ଯାଞ୍ଚ କରନ୍ତୁ।")),
 "Tomato_Leaf_Mold": ("Medium",
  ("Pale yellow spots on top of the leaf and olive-grey mold underneath, common in humid conditions.",
   "पत्ती के ऊपर हल्के पीले धब्बे और नीचे जैतूनी-स्लेटी फफूंद। यह नमी वाले मौसम में आम है।",
   "ପତ୍ର ଉପରେ ହାଲୁକା ହଳଦିଆ ଦାଗ ଓ ତଳେ ଧୂସର-ସବୁଜ କବକ। ଏହା ଆର୍ଦ୍ର ପାଗରେ ଅଧିକ ଦେଖାଯାଏ।"),
  [("Improve airflow by pruning lower leaves.",
    "नीचे की पत्तियाँ छाँटकर हवा का आवागमन बढ़ाएँ।",
    "ତଳ ପତ୍ର ଛାଣି ପବନ ଚଳାଚଳ ବଢ଼ାନ୍ତୁ।"),
   ("Do not wet the leaves when watering.",
    "पानी देते समय पत्तियाँ गीली न करें।",
    "ପାଣି ଦେବା ବେଳେ ପତ୍ର ଓଦା କରନ୍ତୁ ନାହିଁ।"),
   ("Spray sulfur or copper fungicide as per the label.",
    "लेबल के अनुसार सल्फर या कॉपर फफूंदनाशक छिड़कें।",
    "ଲେବଲ୍ ଅନୁସାରେ ଗନ୍ଧକ କିମ୍ବା ତମ୍ବା ଆଧାରିତ କବକନାଶକ ସିଞ୍ଚନ୍ତୁ।")],
  ("Reduce humidity, space plants well, and choose resistant varieties.",
   "नमी कम रखें, पौधों के बीच दूरी रखें और रोग-प्रतिरोधी किस्में चुनें।",
   "ଆର୍ଦ୍ରତା କମ୍ ରଖନ୍ତୁ, ଗଛ ମଧ୍ୟରେ ଦୂରତା ରଖନ୍ତୁ ଏବଂ ରୋଗ ପ୍ରତିରୋଧୀ ପ୍ରଜାତି ବାଛନ୍ତୁ।")),
 "Tomato_Septoria_leaf_spot": ("Medium",
  ("Many small round spots with grey centres and dark edges, mostly on lower leaves.",
   "कई छोटे गोल धब्बे, बीच में स्लेटी और किनारे गहरे। ज़्यादातर निचली पत्तियों पर।",
   "ଅନେକ ଛୋଟ ଗୋଲ ଦାଗ, ମଝିରେ ଧୂସର ଓ ଧାରରେ ଗାଢ଼। ପ୍ରାୟତଃ ତଳ ପତ୍ରରେ।"),
  [("Remove spotted lower leaves.",
    "धब्बे वाली निचली पत्तियाँ तोड़ दें।",
    "ଦାଗ ଥିବା ତଳ ପତ୍ର ତୋଳି ଦିଅନ୍ତୁ।"),
   ("Mulch the soil and avoid overhead watering.",
    "मिट्टी पर मल्चिंग करें और ऊपर से पानी न दें।",
    "ମାଟି ଉପରେ ମଲଚିଂ କରନ୍ତୁ ଓ ଉପରୁ ପାଣି ଦିଅନ୍ତୁ ନାହିଁ।"),
   ("Spray neem or copper fungicide as per the label.",
    "लेबल के अनुसार नीम या कॉपर फफूंदनाशक छिड़कें।",
    "ଲେବଲ୍ ଅନୁସାରେ ନିମ୍ କିମ୍ବା ତମ୍ବା ଆଧାରିତ କବକନାଶକ ସିଞ୍ଚନ୍ତୁ।")],
  ("Rotate crops for 2 to 3 years and clear plant debris after harvest.",
   "2-3 साल फसल चक्र अपनाएँ और कटाई के बाद पौधों के अवशेष साफ़ करें।",
   "2-3 ବର୍ଷ ଫସଲ ବଦଳାନ୍ତୁ ଏବଂ ଅମଳ ପରେ ଗଛର ଅବଶିଷ୍ଟାଂଶ ସଫା କରନ୍ତୁ।")),
 "Tomato_Spider_mites_Two_spotted_spider_mite": ("Medium",
  ("Tiny yellow dots on leaves and fine webbing underneath, worse in hot, dry weather.",
   "पत्तियों पर छोटे पीले बिंदु और नीचे महीन जाला। गर्म, सूखे मौसम में ज़्यादा होता है।",
   "ପତ୍ରରେ ଛୋଟ ହଳଦିଆ ଦାଗ ଓ ତଳେ ପତଳା ଜାଲ। ଗରମ, ଶୁଖିଲା ପାଗରେ ଅଧିକ ହୁଏ।"),
  [("Spray a strong jet of water under the leaves.",
    "पत्तियों के नीचे पानी की तेज़ धार से छिड़काव करें।",
    "ପତ୍ର ତଳେ ପାଣିର ଜୋରଦାର ଧାରା ଦିଅନ୍ତୁ।"),
   ("Spray neem oil or soap solution under the leaves every 5 to 7 days.",
    "हर 5-7 दिन में पत्तियों के नीचे नीम का तेल या साबुन का घोल छिड़कें।",
    "ପ୍ରତି 5-7 ଦିନରେ ପତ୍ର ତଳେ ନିମ୍ ତେଲ କିମ୍ବା ସାବୁନ ଘୋଳ ସିଞ୍ଚନ୍ତୁ।"),
   ("Remove heavily infested leaves.",
    "ज़्यादा प्रभावित पत्तियाँ तोड़ दें।",
    "ଅଧିକ ପ୍ରଭାବିତ ପତ୍ର ତୋଳି ଦିଅନ୍ତୁ।")],
  ("Avoid drought stress and dusty conditions, and protect natural predators like ladybugs.",
   "पौधों को सूखे और धूल से बचाएँ तथा लेडीबग जैसे मित्र कीटों की रक्षा करें।",
   "ଗଛକୁ ଶୁଖିବା ଓ ଧୂଳିରୁ ବଞ୍ଚାନ୍ତୁ ଏବଂ ଲେଡିବଗ୍ ଭଳି ବନ୍ଧୁ ପୋକଙ୍କୁ ରକ୍ଷା କରନ୍ତୁ।")),
 "Tomato__Target_Spot": ("Medium",
  ("Brown spots with rings and yellow halos that can spread to fruit.",
   "छल्लेदार भूरे धब्बे जिनके चारों ओर पीला घेरा होता है। यह फलों तक फैल सकता है।",
   "ବାଦାମୀ ଦାଗ, ଚାରିପାଖେ ହଳଦିଆ ଘେରା ଓ ଗାର ଥାଏ। ଏହା ଫଳକୁ ମଧ୍ୟ ବ୍ୟାପିପାରେ।"),
  [("Remove infected leaves and fallen debris.",
    "संक्रमित पत्तियाँ और गिरे हुए अवशेष हटाएँ।",
    "ସଂକ୍ରମିତ ପତ୍ର ଓ ଝଡ଼ିଥିବା ଅବଶିଷ୍ଟାଂଶ ହଟାନ୍ତୁ।"),
   ("Spray copper fungicide as per the label.",
    "लेबल के अनुसार कॉपर फफूंदनाशक छिड़कें।",
    "ଲେବଲ୍ ଅନୁସାରେ ତମ୍ବା ଆଧାରିତ କବକନାଶକ ସିଞ୍ଚନ୍ତୁ।"),
   ("Open up the plant canopy for airflow.",
    "हवा के आवागमन के लिए पौधों की घनी डालियाँ छाँटें।",
    "ପବନ ଚଳାଚଳ ପାଇଁ ଗଛର ଘନ ଡାଳ ଛାଣନ୍ତୁ।")],
  ("Rotate crops, stake plants, and avoid overhead watering.",
   "फसल चक्र अपनाएँ, पौधों को सहारा दें और ऊपर से पानी न दें।",
   "ଫସଲ ବଦଳାନ୍ତୁ, ଗଛକୁ ଖୁଣ୍ଟରେ ବାନ୍ଧନ୍ତୁ ଓ ଉପରୁ ପାଣି ଦିଅନ୍ତୁ ନାହିଁ।")),
 "Tomato__Tomato_YellowLeaf__Curl_Virus": ("High",
  ("Leaves curl upward and turn yellow, and the plant is stunted. Spread by whiteflies. There is no cure.",
   "पत्तियाँ ऊपर की ओर मुड़कर पीली हो जाती हैं और पौधा बौना रह जाता है। यह सफेद मक्खी से फैलता है। इसका कोई इलाज नहीं है।",
   "ପତ୍ର ଉପରକୁ କୁଞ୍ଚି ହଳଦିଆ ହୋଇଯାଏ ଓ ଗଛ ବଢ଼େ ନାହିଁ। ଏହା ଧଳା ମାଛି ଦ୍ୱାରା ବ୍ୟାପେ। ଏହାର କୌଣସି ଚିକିତ୍ସା ନାହିଁ।"),
  [("Remove and destroy infected plants early.",
    "संक्रमित पौधों को जल्दी उखाड़कर नष्ट करें।",
    "ସଂକ୍ରମିତ ଗଛ ଶୀଘ୍ର ଉପାଡ଼ି ନଷ୍ଟ କରନ୍ତୁ।"),
   ("Control whiteflies with yellow sticky traps and neem oil spray.",
    "पीले चिपचिपे जाल और नीम के तेल से सफेद मक्खी को नियंत्रित करें।",
    "ହଳଦିଆ ଅଠାଯୁକ୍ତ ଫାଶ ଓ ନିମ୍ ତେଲ ଦ୍ୱାରା ଧଳା ମାଛି ନିୟନ୍ତ୍ରଣ କରନ୍ତୁ।"),
   ("Protect nursery seedlings with a fine net.",
    "नर्सरी के पौधों को महीन जाली से ढकें।",
    "ନର୍ସରୀ ଚାରାକୁ ମିହିନ ଜାଲରେ ଘୋଡ଼ାନ୍ତୁ।")],
  ("Plant resistant varieties, remove weeds, and check seedlings before planting.",
   "प्रतिरोधी किस्में लगाएँ, खरपतवार हटाएँ और रोपाई से पहले पौध की जाँच करें।",
   "ପ୍ରତିରୋଧୀ ପ୍ରଜାତି ଲଗାନ୍ତୁ, ବଣଘାସ ହଟାନ୍ତୁ ଏବଂ ରୋପଣ ପୂର୍ବରୁ ଚାରା ଯାଞ୍ଚ କରନ୍ତୁ।")),
 "Tomato__Tomato_mosaic_virus": ("High",
  ("Mottled light and dark green patches and distorted leaves. There is no cure, and it spreads by touch and tools.",
   "पत्तियों पर हल्के-गहरे हरे चितकबरे धब्बे और विकृत आकार। इसका कोई इलाज नहीं है; यह हाथ और औज़ारों से फैलता है।",
   "ପତ୍ରରେ ହାଲୁକା ଓ ଗାଢ଼ ସବୁଜ ଛିଟିକା ଦାଗ ଓ ପତ୍ର ବିକୃତ ହୁଏ। ଏହାର ଚିକିତ୍ସା ନାହିଁ; ଏହା ହାତ ଓ ଯନ୍ତ୍ରପାତି ଦ୍ୱାରା ବ୍ୟାପେ।"),
  [("Remove and destroy infected plants.",
    "संक्रमित पौधों को उखाड़कर नष्ट करें।",
    "ସଂକ୍ରମିତ ଗଛ ଉପାଡ଼ି ନଷ୍ଟ କରନ୍ତୁ।"),
   ("Wash hands with soap and disinfect tools after touching infected plants.",
    "संक्रमित पौधे छूने के बाद साबुन से हाथ धोएँ और औज़ार कीटाणुरहित करें।",
    "ସଂକ୍ରମିତ ଗଛ ଛୁଇଁବା ପରେ ସାବୁନରେ ହାତ ଧୁଅନ୍ତୁ ଓ ଯନ୍ତ୍ରପାତି ଜୀବାଣୁମୁକ୍ତ କରନ୍ତୁ।"),
   ("Do not touch healthy plants after handling sick ones.",
    "बीमार पौधे छूने के बाद स्वस्थ पौधों को न छुएँ।",
    "ରୋଗୀ ଗଛ ଛୁଇଁବା ପରେ ସୁସ୍ଥ ଗଛ ଛୁଅଁନ୍ତୁ ନାହିଁ।")],
  ("Use certified seed and resistant varieties, and avoid handling tobacco before touching plants.",
   "प्रमाणित बीज और प्रतिरोधी किस्में लें, और तंबाकू छूने के बाद पौधों को न छुएँ।",
   "ପ୍ରମାଣିତ ବିହନ ଓ ପ୍ରତିରୋଧୀ ପ୍ରଜାତି ବ୍ୟବହାର କରନ୍ତୁ, ଏବଂ ତମାଖୁ ଛୁଇଁବା ପରେ ଗଛ ଛୁଅଁନ୍ତୁ ନାହିଁ।")),
 "Tomato_healthy": ("None",
  ("No disease signs found on this leaf.",
   "इस पत्ती में रोग के लक्षण नहीं मिले।",
   "ଏହି ପତ୍ରରେ ରୋଗର ଲକ୍ଷଣ ମିଳିଲା ନାହିଁ।"),
  [("Keep watering at the base of the plant.",
    "पानी पौधे की जड़ में दें।",
    "ଗଛ ମୂଳରେ ପାଣି ଦିଅନ୍ତୁ।"),
   ("Check leaves once a week.",
    "हफ्ते में एक बार पत्तियों की जाँच करें।",
    "ସପ୍ତାହରେ ଥରେ ପତ୍ର ଯାଞ୍ଚ କରନ୍ତୁ।"),
   ("Remove yellowing lower leaves.",
    "पीली पड़ती निचली पत्तियाँ हटा दें।",
    "ହଳଦିଆ ହେଉଥିବା ତଳ ପତ୍ର ହଟାନ୍ତୁ।")],
  ("Mulch, feed the plants in a balanced way, and rotate crops each season.",
   "मल्चिंग करें, संतुलित खाद दें और हर मौसम में फसल चक्र अपनाएँ।",
   "ମଲଚିଂ କରନ୍ତୁ, ସନ୍ତୁଳିତ ସାର ଦିଅନ୍ତୁ ଏବଂ ପ୍ରତି ଋତୁରେ ଫସଲ ବଦଳାନ୍ତୁ।")),
}
URG_COLOR = {"High": "#c62828", "Medium": "#ef6c00", "None": "#2e7d32"}

def sharpness(img):
    g = tf.image.resize(img[..., :3], (224, 224)).numpy().mean(axis=2)
    lap = 4*g[1:-1,1:-1] - g[:-2,1:-1] - g[2:,1:-1] - g[1:-1,:-2] - g[1:-1,2:]
    return float(lap.var())

def analyze(img):
    if img is None or min(img.shape[:2]) < 64:
        return None
    s = sharpness(img)
    if s < BLUR_MIN:
        return {"kind": "blur", "s": int(s)}
    x = tf.expand_dims(tf.image.resize(img[..., :3], (224, 224)), 0)
    p = model.predict(x, verbose=0)[0]
    z = np.log(p + 1e-9) / T
    q = np.exp(z - z.max()); q = q / q.sum()
    order = q.argsort()[::-1]
    top = [(int(j), float(q[j])) for j in order[:3]]
    i = top[0][0]; conf = top[0][1] * 100
    return {"kind": "ok" if conf >= 70 else "unsure", "i": i, "conf": conf, "top": top}

def card(body, size, color):
    return ('<div class="res" style="font-size:' + str(size) + 'px;border-left:8px solid ' + color + '">' + body + '</div>')

def render(r, lang, size):
    L = LANGS.index(lang)
    t = lambda k: UI[k][L]
    if r is None:
        return card("<p>" + t("empty") + "</p>", size, "#66bb6a")
    if r["kind"] == "blur":
        b = "<h2>⚠️ " + t("bl_t") + "</h2><p>" + t("bl") + "</p><small>Sharpness " + str(r["s"]) + "</small>"
        return card(b, size, "#ef6c00")
    bars = "<div class='sub'>" + t("top") + "</div>"
    for j, pr in r["top"]:
        bars += ("<div class='bar'><span>" + NAME[names[j]][L] + "</span><div class='track'><div class='fill' style='width:" +
                 str(int(pr*100)) + "%'></div></div><b>" + str(int(pr*100)) + "%</b></div>")
    disc = "<p class='disc'>" + t("disc") + "</p>"
    if r["kind"] == "unsure":
        b = ("<h2>🤔 " + t("ns_t") + " (" + str(int(r["conf"])) + "%)</h2><p>" + t("ns") + "</p><p><b>" + t("closest") +
             ":</b> " + NAME[names[r["i"]]][L] + "</p>" + bars + disc)
        return card(b, size, "#ffb300")
    urg, what, steps, prev = ADVICE[names[r["i"]]]
    col = URG_COLOR[urg]
    level = "High" if r["conf"] >= 85 else "Medium"
    b = ("<h2>🌿 " + NAME[names[r["i"]]][L] + "</h2>"
         "<div class='chips'><span class='chip' style='background:#e8f5e9;color:#1b5e20'>" + t("conf") + ": " + str(int(r["conf"])) + "% (" + t(level) + ")</span>"
         "<span class='chip' style='background:" + col + ";color:#fff'>" + t("urg") + ": " + t(urg) + "</span></div>"
         "<div class='sub'>" + t("what") + "</div><p>" + what[L] + "</p>"
         "<div class='sub'>" + t("now") + "</div><ol>" + "".join("<li>" + s[L] + "</li>" for s in steps) + "</ol>"
         "<div class='sub'>" + t("prev") + "</div><p>" + prev[L] + "</p>")
    if urg != "None":
        b += "<p class='safe'>🧤 " + t("safety") + "</p>"
    b += home_html(names[r['i']], L)
    b += bars + disc
    return card(b, size, col)

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;600;700&family=Noto+Sans+Oriya:wght@400;600;700&family=Poppins:wght@400;600;700&display=swap');
.gradio-container, .dark .gradio-container{--body-background-fill:#eef7ee;--background-fill-primary:#ffffff;--background-fill-secondary:#f3faf3;--block-background-fill:#ffffff;--body-text-color:#1b3a26;--block-label-text-color:#1b3a26;--block-title-text-color:#1b3a26;--input-background-fill:#ffffff;--border-color-primary:#cfe3d0;--block-border-color:#cfe3d0;--button-secondary-background-fill:#e8f5e9;--button-secondary-text-color:#1b5e20;--color-accent:#2e7d32;}
.gradio-container{font-family:'Poppins','Noto Sans Devanagari','Noto Sans Oriya','Kalinga',sans-serif !important;background:linear-gradient(160deg,#e8f5e9 0%,#f1f8e9 55%,#fffde7 100%) !important;}
footer{display:none !important}
.hero{background:linear-gradient(120deg,#1b5e20,#43a047 60%,#9ccc65);border-radius:20px;padding:22px 26px;color:#fff;text-align:center;box-shadow:0 8px 24px rgba(27,94,32,.25)}
.hero h1{font-size:2em;margin:0;color:#fff}.hero h2{font-size:1.25em;margin:.2em 0;color:#f1f8e9;font-weight:600}.hero p{margin:.4em 0 0;opacity:.95}
#go{background:linear-gradient(90deg,#2e7d32,#66bb6a) !important;color:#fff !important;font-weight:700 !important;font-size:1.1em !important;border-radius:14px !important;border:none !important}
.sz button,button.sz{font-weight:700 !important;font-size:1.15em !important;border-radius:12px !important}
.res{background:#fff;color:#1b3a26;padding:1em 1.2em;border-radius:16px;box-shadow:0 6px 18px rgba(0,0,0,.08);line-height:1.6}
.res h2{margin:.1em 0 .4em;font-size:1.4em;color:#1b5e20}.res p,.res li{color:#1b3a26}
.sub{font-weight:700;color:#2e7d32;margin-top:.8em}.chips{display:flex;gap:8px;flex-wrap:wrap;margin:.3em 0}
.chip{padding:.2em .8em;border-radius:999px;font-weight:600;font-size:.85em}
.safe{background:#fff8e1;border-radius:10px;padding:.5em .8em;color:#6d4c00 !important;font-size:.9em}
.bar{display:flex;align-items:center;gap:8px;font-size:.85em;margin:.25em 0}.bar span{width:42%}
.track{flex:1;background:#e8f5e9;border-radius:8px;height:10px}.fill{background:linear-gradient(90deg,#43a047,#9ccc65);height:10px;border-radius:8px}
.home{background:#f1f8e9;border:2px dashed #66bb6a;border-radius:12px;padding:.4em .9em;margin-top:.8em}.home li{margin:.3em 0}
.disc{font-size:.8em;opacity:.75;font-style:italic;margin-top:1em}
</style>"""
HERO = """<div class="hero"><h1>🌿 AI Crop Doctor</h1><h2>फसल डॉक्टर &nbsp;•&nbsp; ଫସଲ ଡାକ୍ତର</h2>
<p>Tomato leaf disease detection with cure advice in English, Hindi and Odia</p>
<p style="font-size:.85em">Use a close-up photo of ONE leaf • एक पत्ती की नज़दीक से फोटो लें • ଗୋଟିଏ ପତ୍ରର ପାଖରୁ ଫଟୋ ନିଅନ୍ତୁ</p></div>"""


QR_HTML = ""
TIPS = {
 0: ["📸 How to take a good photo", "Use daylight, not flash.", "Take a close-up of ONE leaf.", "Hold the phone steady.", "Keep the spots clearly visible.", "Free help: Kisan Call Centre"],
 1: ["📸 अच्छी फोटो कैसे लें", "दिन की रोशनी में फोटो लें, फ्लैश नहीं।", "एक पत्ती की नज़दीक से फोटो लें।", "फोन को स्थिर पकड़ें।", "धब्बे साफ़ दिखाई दें।", "मुफ्त सहायता: किसान कॉल सेंटर"],
 2: ["📸 ଭଲ ଫଟୋ କିପରି ନେବେ", "ଦିନ ଆଲୋକରେ ଫଟୋ ଉଠାନ୍ତୁ, ଫ୍ଲାସ୍ ନୁହେଁ।", "ଗୋଟିଏ ପତ୍ରର ପାଖରୁ ଫଟୋ ଉଠାନ୍ତୁ।", "ଫୋନ୍ ସ୍ଥିର ଧରନ୍ତୁ।", "ଦାଗ ସ୍ପଷ୍ଟ ଦେଖାଯାଉ।", "ମାଗଣା ସହାୟତା: କିଷାନ୍ କଲ୍ ସେଣ୍ଟର୍"],
}
def tips_html(lang):
    t = TIPS[LANGS.index(lang)]
    return ("<div style='background:#fffde7;border:2px dashed #fbc02d;border-radius:14px;padding:.6em 1em;color:#3e3a1f'>"
            "<b>" + t[0] + "</b><ul style='margin:.3em 0 .5em 1.1em'>" + "".join("<li>" + x + "</li>" for x in t[1:5]) +
            "</ul>📞 " + t[5] + ": <b><a href='tel:18001801551' style='color:#1b5e20'>1800-180-1551</a></b></div>")

with gr.Blocks(title="AI Crop Doctor | फसल डॉक्टर") as demo:
    gr.HTML(CSS + CSS2 + hero_html())
    res = gr.State(None)
    size = gr.State(18)
    with gr.Row():
        with gr.Column(scale=5):
            img = gr.Image(type="numpy", label="📷 Tomato leaf | टमाटर की पत्ती | ଟମାଟୋ ପତ୍ର", height=360)
            go = gr.Button("🔍 Check Leaf | पत्ती जाँचें | ପତ୍ର ଯାଞ୍ଚ", elem_id="go")
            qr_box = gr.HTML("")
            tips_box = gr.HTML(tips_html("English"))
        with gr.Column(scale=6):
            lang = gr.Radio(LANGS, value="English", label="🌐 Language | भाषा | ଭାଷା")
            with gr.Row():
                dec = gr.Button("A−  (smaller)", elem_classes="sz")
                inc = gr.Button("A+  (bigger)", elem_classes="sz")
            out = gr.HTML(render(None, "English", 18))
    with gr.Accordion("📱 Scan to try on your phone | फोन पर आज़माएँ | ଫୋନରେ ଚେଷ୍ଟା କରନ୍ତୁ", open=False):
        qr_box = gr.HTML("<p>Loading...</p>")
    demo.load(lambda: QR_HTML, None, qr_box)
    go.click(analyze, img, res).then(render, [res, lang, size], out)
    lang.change(render, [res, lang, size], out)
    demo.load(lambda: QR_HTML, None, qr_box)
    lang.change(tips_html, lang, tips_box)
    inc.click(lambda s: min(s + 2, 36), size, size).then(render, [res, lang, size], out)
    dec.click(lambda s: max(s - 2, 12), size, size).then(render, [res, lang, size], out)

import inspect
_kw = dict(share=True, show_api=False, favicon_path="/content/drive/MyDrive/favicon.png")
_ok = inspect.signature(demo.launch).parameters
import inspect
demo.queue(max_size=20)
_kw2 = dict(max_file_size="10mb", share=True, prevent_thread_lock=True, show_api=False, favicon_path="/content/drive/MyDrive/favicon.png")
_ok2 = inspect.signature(demo.launch).parameters
_res = demo.launch(**{k: v for k, v in _kw2.items() if k in _ok2})
try:
    url = getattr(demo, "share_url", None)
    if not url and isinstance(_res, tuple) and len(_res) > 2:
        url = _res[2]
    if not url:
        raise RuntimeError("no share link found")
    try:
        import qrcode
    except ImportError:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qrcode[pil]"])
        import qrcode
    import base64, io
    q = qrcode.QRCode(box_size=10, border=3, error_correction=qrcode.constants.ERROR_CORRECT_M)
    q.add_data(url); q.make(fit=True)
    im = q.make_image(fill_color="#1b5e20", back_color="white").convert("RGB")
    buf = io.BytesIO(); im.save(buf, "PNG")
    QR_HTML = ("<div style='text-align:center;background:#e8f5e9;border-radius:14px;padding:.7em;color:#1b3a26'>"
        "<b>📱 Scan to try on your phone</b><br>"
        "<img src='data:image/png;base64," + base64.b64encode(buf.getvalue()).decode() + "' style='width:220px;max-width:80%;margin:.4em 0;background:#fff;padding:6px;border-radius:10px'>"
        "<br><span style='font-size:.9em'>फोन कैमरे से स्कैन करें • ଫୋନ୍ କ୍ୟାମେରାରେ ସ୍କାନ୍ କରନ୍ତୁ</span></div>")
    print("LINK:", url)
except Exception as e:
    QR_HTML = ""
    print("QR skipped:", e)
import time
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    pass