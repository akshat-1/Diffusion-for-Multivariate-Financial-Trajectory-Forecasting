"""Out-of-universe stock lists for cross-market verification (none overlap the NIFTY 50
training universe). Sector ids follow the training scheme in scripts/download_nifty50.py:
0 financials, 1 IT & telecom, 2 energy & utilities, 3 autos, 4 consumer, 5 healthcare,
6 metals & materials, 7 industrials / construction / services.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def _flat(groups: Dict[int, List[str]]) -> Dict[str, int]:
    return {tk: sec for sec, tks in groups.items() for tk in tks}


US_LARGE = _flat({
    0: ["JPM", "BAC", "WFC", "GS", "MS", "V", "MA", "BRK-B", "AXP", "C"],
    1: ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AVGO", "ORCL", "CSCO", "IBM", "VZ"],
    2: ["XOM", "CVX", "COP", "NEE", "DUK", "SO"],
    3: ["TSLA", "GM", "F"],
    4: ["AMZN", "WMT", "PG", "KO", "PEP", "COST", "MCD", "HD", "NKE"],
    5: ["UNH", "JNJ", "LLY", "MRK", "ABBV", "PFE"],
    6: ["LIN", "FCX", "NUE"],
    7: ["CAT", "HON", "GE", "UNP", "RTX", "BA"],
})

EUROPE_LARGE = _flat({
    0: ["ALV.DE", "BNP.PA", "SAN.MC", "INGA.AS", "ISP.MI", "UCG.MI", "CS.PA", "MUV2.DE", "DB1.DE", "BBVA.MC"],
    1: ["ASML.AS", "SAP.DE", "IFX.DE", "DTE.DE", "NOKIA.HE", "CAP.PA"],
    2: ["TTE.PA", "ENI.MI", "ENEL.MI", "IBE.MC", "ENGI.PA", "EOAN.DE"],
    3: ["MBG.DE", "BMW.DE", "VOW3.DE", "STLAM.MI", "RACE.MI"],
    4: ["MC.PA", "OR.PA", "RMS.PA", "KER.PA", "ABI.BR", "AD.AS", "ITX.MC", "ADS.DE", "BN.PA", "RI.PA"],
    5: ["SAN.PA", "BAYN.DE", "PHIA.AS", "EL.PA", "FRE.DE"],
    6: ["BAS.DE", "AI.PA", "MT.AS", "SGO.PA"],
    7: ["SIE.DE", "AIR.PA", "SU.PA", "SAF.PA", "DG.PA", "RHM.DE", "DHL.DE"],
})

JAPAN_LARGE = _flat({
    0: ["8306.T", "8316.T", "8411.T", "8766.T", "8591.T", "8604.T"],
    1: ["6758.T", "9984.T", "9432.T", "9433.T", "6861.T", "8035.T", "6857.T", "6501.T", "6702.T", "6098.T"],
    2: ["5020.T", "1605.T", "9501.T", "9503.T"],
    3: ["7203.T", "7267.T", "7201.T", "6902.T", "7269.T", "7270.T"],
    4: ["9983.T", "2914.T", "3382.T", "4452.T", "2502.T", "7974.T"],
    5: ["4502.T", "4568.T", "4519.T", "4503.T", "4543.T"],
    6: ["4063.T", "5401.T", "4901.T", "3407.T"],
    7: ["8001.T", "8058.T", "8031.T", "6367.T", "6301.T", "7011.T", "6954.T", "9020.T", "6273.T"],
})

INDIA_NEXT50 = _flat({
    0: ["BANKBARODA.NS", "CANBK.NS", "PNB.NS", "CHOLAFIN.NS", "ICICIGI.NS", "ICICIPRULI.NS", "PFC.NS",
        "RECLTD.NS", "LICI.NS", "BAJAJHLDNG.NS", "INDUSINDBK.NS"],
    1: ["NAUKRI.NS", "LTIM.NS", "WIPRO.NS", "INDUSTOWER.NS"],
    2: ["ADANIGREEN.NS", "ADANIPOWER.NS", "TATAPOWER.NS", "GAIL.NS", "IOC.NS", "BPCL.NS", "NHPC.NS"],
    3: ["TVSMOTOR.NS", "HEROMOTOCO.NS", "MOTHERSON.NS", "BOSCHLTD.NS"],
    4: ["BRITANNIA.NS", "DABUR.NS", "GODREJCP.NS", "MARICO.NS", "UNITDSPR.NS", "VBL.NS", "HAVELLS.NS",
        "DMART.NS", "PIDILITIND.NS"],
    5: ["TORNTPHARM.NS", "ZYDUSLIFE.NS", "DIVISLAB.NS", "LUPIN.NS"],
    6: ["VEDL.NS", "JINDALSTEL.NS", "AMBUJACEM.NS", "SHREECEM.NS", "NMDC.NS"],
    7: ["DLF.NS", "LODHA.NS", "SIEMENS.NS", "IRCTC.NS", "IRFC.NS", "HAL.NS", "ABB.NS"],
})

UK_LARGE = _flat({
    0: ["HSBA.L", "LLOY.L", "BARC.L", "NWG.L", "STAN.L", "LSEG.L", "PRU.L", "AV.L", "LGEN.L", "III.L"],
    1: ["VOD.L", "BT-A.L", "REL.L", "SGE.L", "AUTO.L"],
    2: ["SHEL.L", "BP.L", "NG.L", "SSE.L", "CNA.L", "SVT.L"],
    4: ["ULVR.L", "DGE.L", "BATS.L", "IMB.L", "TSCO.L", "SBRY.L", "ABF.L", "NXT.L", "CPG.L", "RKT.L", "BRBY.L"],
    5: ["AZN.L", "GSK.L", "HLN.L", "SN.L"],
    6: ["RIO.L", "GLEN.L", "AAL.L", "ANTO.L", "MNDI.L", "JMAT.L"],
    7: ["BA.L", "RR.L", "EXPN.L", "ITRK.L", "BNZL.L", "WEIR.L", "SMIN.L", "IHG.L", "IAG.L", "RTO.L"],
})

HK_LARGE = _flat({
    0: ["0005.HK", "1299.HK", "0939.HK", "1398.HK", "3988.HK", "2318.HK", "0388.HK", "2628.HK", "0011.HK", "3968.HK"],
    1: ["0700.HK", "9988.HK", "3690.HK", "0941.HK", "0762.HK", "0992.HK", "0981.HK", "1810.HK", "9618.HK", "0728.HK"],
    2: ["0883.HK", "0857.HK", "0386.HK", "0002.HK", "0003.HK", "0006.HK", "1088.HK"],
    3: ["1211.HK", "2238.HK", "0175.HK", "2015.HK"],
    4: ["2020.HK", "2319.HK", "0291.HK", "0027.HK", "1928.HK", "0288.HK", "1044.HK"],
    5: ["2269.HK", "1093.HK", "1177.HK"],
    6: ["2899.HK", "0914.HK", "3993.HK"],
    7: ["0001.HK", "0016.HK", "1113.HK", "0066.HK", "0267.HK", "0688.HK", "1109.HK", "0019.HK"],
})

KOREA_LARGE = _flat({
    0: ["105560.KS", "055550.KS", "086790.KS", "316140.KS", "032830.KS", "000810.KS", "006800.KS"],
    1: ["005930.KS", "000660.KS", "035420.KS", "035720.KS", "017670.KS", "030200.KS", "066570.KS", "009150.KS",
        "018260.KS"],
    2: ["015760.KS", "096770.KS", "010950.KS", "036460.KS"],
    3: ["005380.KS", "000270.KS", "012330.KS", "161390.KS"],
    4: ["051900.KS", "090430.KS", "033780.KS", "097950.KS", "139480.KS", "004170.KS", "271560.KS", "008770.KS"],
    5: ["207940.KS", "068270.KS", "128940.KS", "000100.KS"],
    6: ["005490.KS", "051910.KS", "006400.KS", "011170.KS", "010130.KS", "004020.KS"],
    7: ["028260.KS", "009540.KS", "034020.KS", "000720.KS", "010140.KS", "003490.KS", "012450.KS", "047810.KS",
        "011200.KS"],
})

AUSTRALIA_LARGE = _flat({
    0: ["CBA.AX", "WBC.AX", "NAB.AX", "ANZ.AX", "MQG.AX", "QBE.AX", "SUN.AX", "IAG.AX", "ASX.AX"],
    1: ["TLS.AX", "XRO.AX", "WTC.AX", "CPU.AX", "REA.AX", "CAR.AX"],
    2: ["WDS.AX", "STO.AX", "ORG.AX", "AGL.AX", "APA.AX"],
    4: ["WES.AX", "WOW.AX", "COL.AX", "TWE.AX", "JBH.AX", "HVN.AX", "ALL.AX", "DMP.AX"],
    5: ["CSL.AX", "RMD.AX", "COH.AX", "SHL.AX", "RHC.AX"],
    6: ["BHP.AX", "RIO.AX", "FMG.AX", "NST.AX", "S32.AX", "MIN.AX", "PLS.AX", "JHX.AX", "AMC.AX", "BSL.AX",
        "EVN.AX", "IGO.AX"],
    7: ["TCL.AX", "BXB.AX", "QAN.AX", "SGP.AX", "GMG.AX", "SCG.AX", "AZJ.AX", "DXS.AX"],
})

CANADA_LARGE = _flat({
    0: ["RY.TO", "TD.TO", "BNS.TO", "BMO.TO", "CM.TO", "MFC.TO", "SLF.TO", "BN.TO", "POW.TO", "IFC.TO", "NA.TO",
        "GWO.TO"],
    1: ["SHOP.TO", "CSU.TO", "OTEX.TO", "BCE.TO", "T.TO", "RCI-B.TO", "GIB-A.TO"],
    2: ["ENB.TO", "CNQ.TO", "SU.TO", "TRP.TO", "CVE.TO", "IMO.TO", "FTS.TO", "EMA.TO", "PPL.TO", "TOU.TO"],
    3: ["MG.TO"],
    4: ["ATD.TO", "L.TO", "DOL.TO", "MRU.TO", "QSR.TO", "GIL.TO", "CTC-A.TO", "WN.TO"],
    6: ["NTR.TO", "ABX.TO", "AEM.TO", "FNV.TO", "WPM.TO", "TECK-B.TO", "FM.TO", "CCO.TO"],
    7: ["CNR.TO", "CP.TO", "WCN.TO", "TRI.TO", "CAE.TO", "WSP.TO", "STN.TO", "TFII.TO"],
})

UNIVERSES: Dict[str, Tuple[Dict[str, int], str]] = {
    # name -> (ticker -> sector_id, local timezone for "is today's bar final?")
    "us_large": (US_LARGE, "America/New_York"),
    "europe_large": (EUROPE_LARGE, "Europe/Paris"),
    "japan_large": (JAPAN_LARGE, "Asia/Tokyo"),
    "india_next50": (INDIA_NEXT50, "Asia/Kolkata"),
    # training-pool extensions (2026-12-02); not in the daily live routine unless listed in LIVE_UNIVERSES
    "uk_large": (UK_LARGE, "Europe/London"),
    "hk_large": (HK_LARGE, "Asia/Hong_Kong"),
    "korea_large": (KOREA_LARGE, "Asia/Seoul"),
    "australia_large": (AUSTRALIA_LARGE, "Australia/Sydney"),
    "canada_large": (CANADA_LARGE, "America/Toronto"),
}

# universes scored / registered by the daily live routine (cross_market_eval / cross_market_live defaults)
LIVE_UNIVERSES = ("us_large", "europe_large", "japan_large", "india_next50")

# local close + buffer after which the day's bar is treated as final
SESSION_FINAL_LOCAL = {"America/New_York": (16, 30), "Europe/Paris": (18, 0), "Asia/Tokyo": (15, 45),
                       "Asia/Kolkata": (16, 0), "Europe/London": (17, 0), "Asia/Hong_Kong": (16, 30),
                       "Asia/Seoul": (16, 0), "Australia/Sydney": (16, 30), "America/Toronto": (16, 30)}
