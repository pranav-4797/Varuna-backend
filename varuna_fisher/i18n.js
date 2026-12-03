// Built-in languages work fully offline. Other coastal languages are fetched once from
// /public/i18n/<lang> (Gemini-translated, cached server-side) and kept in localStorage.
// NOTE: Marathi and Hindi below must be reviewed by a native speaker before public release.
export const LANGS = { en: "English", mr: "मराठी", hi: "हिन्दी", gu: "ગુજરાતી", ml: "മലയാളം", ta: "தமிழ்", te: "తెలుగు", kn: "ಕನ್ನಡ", bn: "বাংলা" };
export const SPEECH = { en: "en-IN", mr: "mr-IN", hi: "hi-IN", gu: "gu-IN", ml: "ml-IN", ta: "ta-IN", te: "te-IN", kn: "kn-IN", bn: "bn-IN" };

export const BUILTIN = {
  en: {
    go: "Good to go", caution: "Be careful", no_go: "Stay ashore", unknown: "No data",
    speak: "Speak", type_instead: "Type instead", fish_zone: "Fish zone", advice: "Advice", waves: "Waves", gusts: "Gusts", wind: "Wind", swell: "Swell", current: "Current", tide: "Tide", sea_temp: "Sea temp", visibility: "Visibility", limit: "limit", readings: "Sea now",
    ask: "Ask Varuna", listening: "Listening...", sos: "SOS", sos_hold: "Hold to send SOS",
    sos_sent: "Help request sent. Stay calm. Keep your phone on.", i_am_safe: "I am safe, cancel",
    start_trip: "Start trip", i_am_back: "I am back safely", trip_active: "Trip in progress",
    return_by: "Return by", hours: "hours", home: "Home", map: "Map", trip: "Trip", alerts: "Alerts",
    evidence: "Why?", updated: "Updated", offline: "Offline. Showing last saved advice.",
    boundary_near: "Near the sea boundary. Check your position.", type_or_speak: "Type or speak your question",
    send: "Send", sign_in: "Sign in with Google", language: "Language",
    share_position: "Share my position with the Coast Guard during this trip",
    ai_note: "Advice is explained by AI. The Go / Caution / No-go signal comes from live data thresholds.",
  },
  hi: {
    go: "जा सकते हैं", caution: "सावधान रहें", no_go: "किनारे पर रहें", unknown: "डेटा नहीं",
    speak: "बोलें", type_instead: "लिखकर पूछें", fish_zone: "मछली क्षेत्र", advice: "सलाह", waves: "लहरें", gusts: "तेज़ झोंके", wind: "हवा", swell: "ऊँची लहरें", current: "धारा", tide: "ज्वार", sea_temp: "समुद्र का तापमान", visibility: "दृश्यता", limit: "सीमा", readings: "अभी समुद्र",
    ask: "वरुण से पूछें", listening: "सुन रहा हूँ...", sos: "SOS", sos_hold: "SOS भेजने के लिए दबाए रखें",
    sos_sent: "मदद का अनुरोध भेज दिया गया। शांत रहें। फ़ोन चालू रखें।", i_am_safe: "मैं सुरक्षित हूँ, रद्द करें",
    start_trip: "यात्रा शुरू करें", i_am_back: "मैं सुरक्षित लौट आया", trip_active: "यात्रा जारी है",
    return_by: "वापसी का समय", hours: "घंटे", home: "होम", map: "नक्शा", trip: "यात्रा", alerts: "चेतावनियाँ",
    evidence: "क्यों?", updated: "अपडेट", offline: "ऑफ़लाइन। आखिरी सहेजी सलाह दिख रही है।",
    boundary_near: "समुद्री सीमा के पास हैं। अपनी स्थिति जाँचें।", type_or_speak: "अपना सवाल लिखें या बोलें",
    send: "भेजें", sign_in: "Google से साइन इन करें", language: "भाषा",
    share_position: "इस यात्रा में तटरक्षक के साथ अपनी स्थिति साझा करें",
    ai_note: "सलाह AI समझाता है। जाएँ / सावधान / न जाएँ का संकेत लाइव डेटा की सीमाओं से आता है।",
  },
  mr: {
    go: "जाऊ शकता", caution: "सावध रहा", no_go: "किनाऱ्यावर थांबा", unknown: "माहिती नाही",
    speak: "बोला", type_instead: "लिहून विचारा", fish_zone: "मासेमारी क्षेत्र", advice: "सल्ला", waves: "लाटा", gusts: "जोरदार झोत", wind: "वारा", swell: "मोठ्या लाटा", current: "प्रवाह", tide: "भरती-ओहोटी", sea_temp: "समुद्राचे तापमान", visibility: "दृश्यमानता", limit: "मर्यादा", readings: "आता समुद्र",
    ask: "वरुणला विचारा", listening: "ऐकत आहे...", sos: "SOS", sos_hold: "SOS पाठवण्यासाठी दाबून ठेवा",
    sos_sent: "मदतीची विनंती पाठवली. शांत रहा. फोन चालू ठेवा.", i_am_safe: "मी सुरक्षित आहे, रद्द करा",
    start_trip: "फेरी सुरू करा", i_am_back: "मी सुखरूप परतलो", trip_active: "फेरी सुरू आहे",
    return_by: "परतण्याची वेळ", hours: "तास", home: "मुख्य", map: "नकाशा", trip: "फेरी", alerts: "सूचना",
    evidence: "का?", updated: "अद्ययावत", offline: "ऑफलाइन. शेवटचा जतन केलेला सल्ला दाखवत आहे.",
    boundary_near: "सागरी सीमेजवळ आहात. आपले स्थान तपासा.", type_or_speak: "तुमचा प्रश्न लिहा किंवा बोला",
    send: "पाठवा", sign_in: "Google ने साइन इन करा", language: "भाषा",
    share_position: "या फेरीत तटरक्षक दलासोबत माझे स्थान शेअर करा",
    ai_note: "सल्ला AI समजावून सांगते. जा / सावधान / जाऊ नका हा संकेत थेट माहितीच्या मर्यादांवरून येतो.",
  },
};
