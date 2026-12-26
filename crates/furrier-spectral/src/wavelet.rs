//! Discrete Wavelet Transforms (`DWT`, `IDWT`, multi-level `wavedec`/`waverec`, 2D separable
//! `dwt_2d`/`idwt_2d`, undecimated `MODWT`/`IMODWT`), FFT-based Continuous Wavelet Transform
//! (`CWT`), Synchrosqueezed STFT (`SST`), and Time-Frequency Reassigned Spectrograms.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_1_SQRT_2, TAU};

use broomstick_complex::{Complex, Complex64};
use broomstick_core::{Elementary, Float};
use dyn_stack::{MemBuffer, MemStack};
use furrier_core::{FftPlan, RfftPlan};

use crate::SpectralError;

/// Maximum tap count across all built-in orthogonal wavelet families (`Daubechies(20)` has 40 taps).
const MAX_ORTHO_TAPS: usize = 40;

#[allow(clippy::excessive_precision)]
mod tables {
    // Exact 17-digit orthogonal wavelet scaling filters (sum = sqrt(2), ||h||_2 = 1).
    pub(super) const DB1_LO: [f64; 2] = [
        core::f64::consts::FRAC_1_SQRT_2,
        core::f64::consts::FRAC_1_SQRT_2,
    ];
    pub(super) const DB2_LO: [f64; 4] = [
        -1.29409522551260370e-01,
        2.24143868042013389e-01,
        8.36516303737807942e-01,
        4.82962913144534156e-01,
    ];
    pub(super) const DB3_LO: [f64; 6] = [
        3.52262918857095333e-02,
        -8.54412738820266582e-02,
        -1.35011020010254584e-01,
        4.59877502118491543e-01,
        8.06891509311092547e-01,
        3.32670552950082632e-01,
    ];
    pub(super) const DB4_LO: [f64; 8] = [
        -1.05974017850690317e-02,
        3.28830116668851966e-02,
        3.08413818355607640e-02,
        -1.87034811719093086e-01,
        -2.79837694168598543e-02,
        6.30880767929858921e-01,
        7.14846570552915672e-01,
        2.30377813308896506e-01,
    ];
    pub(super) const DB5_LO: [f64; 10] = [
        3.33572528547377125e-03,
        -1.25807519990819988e-02,
        -6.24149021279827437e-03,
        7.75714938400457188e-02,
        -3.22448695846383748e-02,
        -2.42294887066382025e-01,
        1.38428145901320743e-01,
        7.24308528437772936e-01,
        6.03829269797189649e-01,
        1.60102397974192928e-01,
    ];
    pub(super) const DB6_LO: [f64; 12] = [
        -1.07730108530847959e-03,
        4.77725751094551076e-03,
        5.53842201161496126e-04,
        -3.15820393174860298e-02,
        2.75228655303057269e-02,
        9.75016055873230425e-02,
        -1.29766867567261940e-01,
        -2.26264693965439828e-01,
        3.15250351709197629e-01,
        7.51133908021095364e-01,
        4.94623890398453059e-01,
        1.11540743350109467e-01,
    ];
    pub(super) const DB7_LO: [f64; 14] = [
        3.53713799974520241e-04,
        -1.80164070404749085e-03,
        4.29577972921366515e-04,
        1.25509985560998405e-02,
        -1.65745416306668815e-02,
        -3.80299369350144134e-02,
        8.06126091510830783e-02,
        7.13092192668302594e-02,
        -2.24036184993874982e-01,
        -1.43906003928564979e-01,
        4.69782287405193122e-01,
        7.29132090846235092e-01,
        3.96539319481917285e-01,
        7.78520540850091841e-02,
    ];
    pub(super) const DB8_LO: [f64; 16] = [
        -1.17476784124769535e-04,
        6.75449406450569331e-04,
        -3.91740373376947050e-04,
        -4.87035299345157414e-03,
        8.74609404740577662e-03,
        1.39810279173982824e-02,
        -4.40882539307947546e-02,
        -1.73693010018075474e-02,
        1.28747426620478472e-01,
        4.72484573913282795e-04,
        -2.84015542961546907e-01,
        -1.58291052563493059e-02,
        5.85354683654206731e-01,
        6.75630736297289758e-01,
        3.12871590914299946e-01,
        5.44158422431040081e-02,
    ];
    pub(super) const DB9_LO: [f64; 18] = [
        3.93473203162716026e-05,
        -2.51963188942710124e-04,
        2.30385763523195973e-04,
        1.84764688305622655e-03,
        -4.28150368246343026e-03,
        -4.72320475775139716e-03,
        2.23616621236790956e-02,
        2.50947114831451973e-04,
        -6.76328290613299743e-02,
        3.07256814793333798e-02,
        1.48540749338106376e-01,
        -9.68407832229764565e-02,
        -2.93273783279174916e-01,
        1.33197385825007564e-01,
        6.57288078051300517e-01,
        6.04823123690111153e-01,
        2.43834674612590341e-01,
        3.80779473638783450e-02,
    ];
    pub(super) const DB10_LO: [f64; 20] = [
        -1.32642028945212443e-05,
        9.35886703200695919e-05,
        -1.16466855129285449e-04,
        -6.85856694959711619e-04,
        1.99240529518505613e-03,
        1.39535174705290106e-03,
        -1.07331754833305745e-02,
        3.60655356695616970e-03,
        3.32126740593410019e-02,
        -2.94575368218758134e-02,
        -7.13941471663970817e-02,
        9.30573646035723484e-02,
        1.27369340335793252e-01,
        -1.95946274377377050e-01,
        -2.49846424327315381e-01,
        2.81172343660577473e-01,
        6.88459039453603538e-01,
        5.27201188931725628e-01,
        1.88176800077691497e-01,
        2.66700579005555542e-02,
    ];
    pub(super) const DB11_LO: [f64; 22] = [
        4.49427427723651031e-06,
        -3.46349841869849956e-05,
        5.44390746993684746e-05,
        2.49152523552823480e-04,
        -8.93023250666264605e-04,
        -3.08592858815143190e-04,
        4.92841765605904134e-03,
        -3.34085887301444539e-03,
        -1.53648209062015994e-02,
        2.08409043601810624e-02,
        3.13350902190460759e-02,
        -6.64387856950252043e-02,
        -4.64799551166841865e-02,
        1.49812012466378486e-01,
        6.60435881966831978e-02,
        -2.74230846817946960e-01,
        -1.62275245027490356e-01,
        4.11964368947907444e-01,
        6.85686774916200559e-01,
        4.49899764356045340e-01,
        1.44067021150624502e-01,
        1.86942977614710827e-02,
    ];
    pub(super) const DB12_LO: [f64; 24] = [
        -1.52907175806851093e-06,
        1.27769522193797666e-05,
        -2.42415457570307852e-05,
        -8.85041092082043202e-05,
        3.88653062820931434e-04,
        6.54512821250959586e-06,
        -2.17950361862776030e-03,
        2.24860724099523778e-03,
        6.71149900879550957e-03,
        -1.28408251983006833e-02,
        -1.22186490697482799e-02,
        4.15462774950844382e-02,
        1.08491302558221848e-02,
        -9.64321200965070763e-02,
        5.35956967435215030e-03,
        1.82478605927579668e-01,
        -2.37792572560697260e-02,
        -3.16178453752785527e-01,
        -4.47638856537746280e-02,
        5.15886478427815653e-01,
        6.57198722579307115e-01,
        3.77355135214212656e-01,
        1.09566272821185154e-01,
        1.31122579572295183e-02,
    ];
    pub(super) const DB13_LO: [f64; 26] = [
        5.22003509845486436e-07,
        -4.70041647936086831e-06,
        1.04419305714081377e-05,
        3.06785375793254965e-05,
        -1.65128988556505489e-04,
        4.92515251262894642e-05,
        9.32326130867263347e-04,
        -1.31567391189229893e-03,
        -2.76191123465686222e-03,
        7.25558940161756625e-03,
        3.92394144879741613e-03,
        -2.38314207103236496e-02,
        2.37997225405907863e-03,
        5.61394771002834275e-02,
        -2.64884064753436940e-02,
        -1.05807618187934327e-01,
        7.29489336567771679e-02,
        1.79476079429339852e-01,
        -1.24576730750815254e-01,
        -3.14972907711388639e-01,
        8.69857261796472409e-02,
        5.88889570431218923e-01,
        6.11055851158787688e-01,
        3.11996322160438044e-01,
        8.28612438729027789e-02,
        9.20213353896236728e-03,
    ];
    pub(super) const DB14_LO: [f64; 28] = [
        -1.78713996831135919e-07,
        1.72499467536781268e-06,
        -4.38970490178139422e-06,
        -1.03372091845707742e-05,
        6.87550425269750935e-05,
        -4.17772457703725965e-05,
        -3.86831947312954504e-04,
        7.08021154235527863e-04,
        1.06169108560676194e-03,
        -3.84963886802218739e-03,
        -7.46218989268384973e-04,
        1.27894932663334092e-02,
        -5.61504953035695930e-03,
        -3.01853515403906342e-02,
        2.69814083079129158e-02,
        5.52371262592160420e-02,
        -7.15489555040461356e-02,
        -8.67484115681696893e-02,
        1.39989016584460696e-01,
        1.38395213864806604e-01,
        -2.18033529993276048e-01,
        -2.71688552278748052e-01,
        2.18670687758906523e-01,
        6.31187849104856813e-01,
        5.54305617940893836e-01,
        2.54850267792621377e-01,
        6.23647588493988977e-02,
        6.46115346008794764e-03,
    ];
    pub(super) const DB15_LO: [f64; 30] = [
        6.13335991330575202e-08,
        -6.31688232588166450e-07,
        1.81127040794057719e-06,
        3.36298718173758000e-06,
        -2.81332962660478136e-05,
        2.57926991553189358e-05,
        1.55896489920599735e-04,
        -3.59565244362468795e-04,
        -3.73482354137616977e-04,
        1.94332398038221145e-03,
        -2.41756490761624272e-04,
        -6.48773456031574540e-03,
        5.10100036040754285e-03,
        1.50839180278359020e-02,
        -2.08100501696930826e-02,
        -2.57670073284399642e-02,
        5.47805505845076132e-02,
        3.38771439235076854e-02,
        -1.11120936037231693e-01,
        -3.96661765557909454e-02,
        1.90146714007122991e-01,
        6.52829528487728211e-02,
        -2.88882596566965633e-01,
        -1.93204139609145426e-01,
        3.39002535454731524e-01,
        6.45813140357424320e-01,
        4.92631771708139599e-01,
        2.06023863986995737e-01,
        4.67433948927662712e-02,
        4.53853736157889924e-03,
    ];
    pub(super) const DB16_LO: [f64; 32] = [
        -2.10933963010074312e-08,
        2.30878408685754574e-07,
        -7.36365678545120508e-07,
        -1.04357134231160655e-06,
        1.13366086612762581e-05,
        -1.39456689882088926e-05,
        -6.10359662141093598e-05,
        1.74787245225338170e-04,
        1.14241520038722391e-04,
        -9.41021749359567563e-04,
        4.07896980849712851e-04,
        3.12802338120626898e-03,
        -3.64427962149838991e-03,
        -6.99001456341391634e-03,
        1.39937688598287310e-02,
        1.02976596409559695e-02,
        -3.68883976917301418e-02,
        -7.58897436885773782e-03,
        7.59242360442763109e-02,
        -6.23972275247487197e-03,
        -1.32388305563810399e-01,
        2.73402637527160423e-02,
        2.11190693947104297e-01,
        -2.79182081330282758e-02,
        -3.27063310527917706e-01,
        -8.97510894024896450e-02,
        4.40290256886356923e-01,
        6.37356332083788946e-01,
        4.30312722846003803e-01,
        1.65064283488853131e-01,
        3.49077143236733445e-02,
        3.18922092534773809e-03,
    ];
    pub(super) const DB17_LO: [f64; 34] = [
        7.26749296856160849e-09,
        -8.42394844600267961e-08,
        2.95770093331685689e-07,
        3.01654960999455729e-07,
        -4.50594247722298836e-06,
        6.99060098507675146e-06,
        2.31868137987459522e-05,
        -8.20480320245339150e-05,
        -2.56101095665484581e-05,
        4.39465427768643690e-04,
        -3.28132519409837971e-04,
        -1.43684530480297622e-03,
        2.30120524215354566e-03,
        2.96799669152609472e-03,
        -8.60292152032285547e-03,
        -3.04298998135463716e-03,
        2.27336765839462711e-02,
        -3.27095553581929375e-03,
        -4.69224383892697383e-02,
        2.23123361781037977e-02,
        8.11059866541608832e-02,
        -5.70914196316769304e-02,
        -1.26815691778286305e-01,
        1.01135489177470270e-01,
        1.97310589565010991e-01,
        -1.26599752215882710e-01,
        -3.28320748363961745e-01,
        2.73149704032936355e-02,
        5.18315764056937800e-01,
        6.10996615684622824e-01,
        3.70350724152641142e-01,
        1.31214903307824399e-01,
        2.59853937036060439e-02,
        2.24180700103731277e-03,
    ];
    pub(super) const DB18_LO: [f64; 36] = [
        -2.50793445494859831e-09,
        3.06883586304517494e-08,
        -1.17609876702823172e-07,
        -7.69163268988517661e-08,
        1.76871298362761550e-06,
        -3.33263447888582197e-06,
        -8.52060253744669594e-06,
        3.74123788074003850e-05,
        -1.53591712353472464e-07,
        -1.98648552311747958e-04,
        2.13581561910340700e-04,
        6.28465682965145735e-04,
        -1.34059629833610658e-03,
        -1.11873266699249714e-03,
        4.94334360546673773e-03,
        1.18630033858117462e-04,
        -1.30514809466120013e-02,
        6.26216795430570728e-03,
        2.66707059264705906e-02,
        -2.37332103958600021e-02,
        -4.45261419029823260e-02,
        5.70512477385368838e-02,
        6.48872162119054491e-02,
        -1.06752246659828492e-01,
        -9.23318841508462829e-02,
        1.67081312763257411e-01,
        1.49533975565377786e-01,
        -2.16480934005142983e-01,
        -2.93654040736558763e-01,
        1.47223111969928155e-01,
        5.71801654888651312e-01,
        5.71826807766607215e-01,
        3.14678941337031726e-01,
        1.03588465822423592e-01,
        1.92885317241463759e-02,
        1.57631021844076053e-03,
    ];
    pub(super) const DB19_LO: [f64; 38] = [
        8.66684883899761893e-10,
        -1.11640206703582589e-08,
        4.63693777578260454e-08,
        1.44708829879784453e-08,
        -6.86275565776914270e-07,
        1.53193147669119301e-06,
        3.01096431629652654e-06,
        -1.66401762971549446e-05,
        5.10595048707388623e-06,
        8.71127046721992292e-05,
        -1.24600791734158777e-04,
        -2.60676135678627996e-04,
        7.35802520505435221e-04,
        3.41808653458595751e-04,
        -2.68755180070158212e-03,
        7.68954359257548376e-04,
        7.04074736710524288e-03,
        -5.86692228101217458e-03,
        -1.39883886785351422e-02,
        1.93755498891761274e-02,
        2.16237674095850485e-02,
        -4.56742262772309102e-02,
        -2.65012362501230413e-02,
        8.69067555558122318e-02,
        2.75843506256286675e-02,
        -1.42785695038736588e-01,
        -3.35185419023028772e-02,
        2.12349743306278482e-01,
        7.46522697081032638e-02,
        -2.85838631755826245e-01,
        -2.28091394215482635e-01,
        2.60894952651038847e-01,
        6.01704549127537902e-01,
        5.24436377464654879e-01,
        2.64388431740896768e-01,
        8.12781132654595562e-02,
        1.42810984507643970e-02,
        1.10866976318171060e-03,
    ];
    pub(super) const DB20_LO: [f64; 40] = [
        -2.99883648961931942e-10,
        4.05612705555183281e-09,
        -1.81484324829969604e-08,
        2.01432202355051265e-10,
        2.63392422627000128e-07,
        -6.84707959700055740e-07,
        -1.01199401001888617e-06,
        7.24124828767362047e-06,
        -4.37614386218399715e-06,
        -3.71058618339471284e-05,
        6.77428082837773011e-05,
        1.01532889736702909e-04,
        -3.85104748699217631e-04,
        -5.34975984399769483e-05,
        1.39255961932313642e-03,
        -8.31562172822556929e-04,
        -3.58149425960962260e-03,
        4.42054238704579078e-03,
        6.72162730225945703e-03,
        -1.38105261371519201e-02,
        -8.78932492390156056e-03,
        3.22942995307695796e-02,
        5.87468181181182662e-03,
        -6.17228996246804579e-02,
        5.63224685730743559e-03,
        1.02291719174442561e-01,
        -2.47168273386135853e-02,
        -1.55458750707267945e-01,
        3.98502464577712018e-02,
        2.28291050819916325e-01,
        -1.67270883090770081e-02,
        -3.26786800434034963e-01,
        -1.39212088011483881e-01,
        3.61502298739331041e-01,
        6.10493238938593863e-01,
        4.72696185310901684e-01,
        2.19942113551397034e-01,
        6.34237804590815218e-02,
        1.05493946249503989e-02,
        7.79953613666846293e-04,
    ];

    pub(super) const SYM2_LO: [f64; 4] = [
        -1.29409522551260370e-01,
        2.24143868042013389e-01,
        8.36516303737807942e-01,
        4.82962913144534156e-01,
    ];
    pub(super) const SYM3_LO: [f64; 6] = [
        3.52262918857095333e-02,
        -8.54412738820266582e-02,
        -1.35011020010254584e-01,
        4.59877502118491543e-01,
        8.06891509311092547e-01,
        3.32670552950082632e-01,
    ];
    pub(super) const SYM4_LO: [f64; 8] = [
        -7.57657147895022115e-02,
        -2.96355276460024929e-02,
        4.97618667632775014e-01,
        8.03738751805132101e-01,
        2.97857795605306064e-01,
        -9.92195435766335260e-02,
        -1.26039672620313035e-02,
        3.22231006040514661e-02,
    ];
    pub(super) const SYM5_LO: [f64; 10] = [
        1.95388827352498268e-02,
        -2.11018340246890423e-02,
        -1.75328089908056234e-01,
        1.66021057645108494e-02,
        6.33978963456792055e-01,
        7.23407690404040737e-01,
        1.99397533976855584e-01,
        -3.91342493023138435e-02,
        2.95194909257062606e-02,
        2.73330683449987677e-02,
    ];
    pub(super) const SYM6_LO: [f64; 12] = [
        -7.80070832503238030e-03,
        1.76771186425400770e-03,
        4.47249017707813876e-02,
        -2.10602925123708484e-02,
        -7.26375227863765849e-02,
        3.37929421728165813e-01,
        7.87641141028651015e-01,
        4.91055941927973749e-01,
        -4.83117425856980573e-02,
        -1.17990111148520024e-01,
        3.49071208422216265e-03,
        1.54041093270448244e-02,
    ];
    pub(super) const SYM7_LO: [f64; 14] = [
        2.29183395405377138e-03,
        -3.28329784746681083e-03,
        -1.81266051313384614e-02,
        2.04642075775460335e-02,
        4.47423494683523784e-02,
        -1.01010920868420298e-01,
        -5.68044768896669716e-02,
        4.83610915682267717e-01,
        7.81921593291728168e-01,
        3.60218460906260196e-01,
        -6.41312898073858190e-02,
        -6.49080035471884809e-02,
        1.72133763008045018e-02,
        1.20154192835491887e-02,
    ];
    pub(super) const SYM8_LO: [f64; 16] = [
        -3.38241595100500277e-03,
        -5.42132331800010718e-04,
        3.16950878115259890e-02,
        7.60748732497660857e-03,
        -1.43294238351272668e-01,
        -6.12733590678110757e-02,
        4.81359651259053389e-01,
        7.77185751699628002e-01,
        3.64441894836178948e-01,
        -5.19458381078818018e-02,
        -2.72190299171034857e-02,
        4.91371796737302899e-02,
        3.80875201389448961e-03,
        -1.49522583370621989e-02,
        -3.02920514724133087e-04,
        1.88995033276768911e-03,
    ];
    pub(super) const SYM9_LO: [f64; 18] = [
        9.75713038692326159e-04,
        -1.02118707327000726e-03,
        -1.13512097330402389e-02,
        8.09048928006974623e-03,
        6.00024512497704804e-02,
        -3.10094848445587844e-02,
        -2.25152857642468091e-01,
        -1.12182874888794339e-02,
        5.86048105089684079e-01,
        7.23371791742751125e-01,
        2.73319279181694130e-01,
        -1.63972764822357814e-02,
        2.62005504103289752e-02,
        4.37939327341915763e-02,
        -4.54237586880387734e-03,
        -1.00387559417729807e-02,
        1.60712546068978086e-03,
        1.53555926025203252e-03,
    ];
    pub(super) const SYM10_LO: [f64; 20] = [
        -4.59329421004652059e-04,
        5.70360836184950092e-05,
        4.59317358531179196e-03,
        -8.04358932016451347e-04,
        -2.03549398123111097e-02,
        5.76491203358114965e-03,
        4.99949720773751535e-02,
        -3.19900568824281126e-02,
        -3.55367404738195850e-02,
        3.83826761067076305e-01,
        7.69510037021097881e-01,
        4.71690666938442915e-01,
        -7.08805357832315713e-02,
        -1.59494278884910606e-01,
        1.16098939037113189e-02,
        4.59272392310915087e-02,
        -1.46538258130461045e-03,
        -8.64129927702214987e-03,
        9.56326707228527279e-05,
        7.70159809114459863e-04,
    ];

    pub(super) const COIF1_LO: [f64; 6] = [
        -7.27326195125264502e-02,
        3.37897662457481762e-01,
        8.52572020211600390e-01,
        3.84864846864857724e-01,
        -7.27326195125264502e-02,
        -1.56557281357919929e-02,
    ];
    pub(super) const COIF2_LO: [f64; 12] = [
        -7.20549445520346976e-04,
        -1.82320887091103208e-03,
        5.61143481936883428e-03,
        2.36801719468477702e-02,
        -5.94344186464310850e-02,
        -7.64885990782807612e-02,
        4.17005184423239028e-01,
        8.12723635449413506e-01,
        3.86110066822762832e-01,
        -6.73725547237255945e-02,
        -4.14649367868717769e-02,
        1.63873364632036410e-02,
    ];
    pub(super) const COIF3_LO: [f64; 18] = [
        -3.45997731972727738e-05,
        -7.09833025063790038e-05,
        4.66216959820402882e-04,
        1.11751877083063030e-03,
        -2.57451768813679680e-03,
        -9.00797613673062422e-03,
        1.58805448636694518e-02,
        3.45550275732977308e-02,
        -8.23019271062998131e-02,
        -7.17998216191548383e-02,
        4.28483476377369998e-01,
        7.93777222626087187e-01,
        4.05176902409118189e-01,
        -6.11233900029725385e-02,
        -6.57719112814693641e-02,
        2.34526961420771646e-02,
        7.78259642567274545e-03,
        -3.79351286438080150e-03,
    ];
    pub(super) const COIF4_LO: [f64; 24] = [
        -1.78499091449334664e-06,
        -3.25964794003075062e-06,
        3.12298615991952647e-05,
        6.23388543127871781e-05,
        -2.59974337122256816e-04,
        -5.89020224633216428e-04,
        1.26656107892566031e-03,
        3.75143469714608619e-03,
        -5.65828380013088349e-03,
        -1.52117281876972110e-02,
        2.50822533379496081e-02,
        3.93344226055891491e-02,
        -9.62204245359526422e-02,
        -6.66274723668171531e-02,
        4.34386033114356529e-01,
        7.82238934424282606e-01,
        4.15308427000682268e-01,
        -5.60773196035692575e-02,
        -8.12667102491937271e-02,
        2.66823046696048338e-02,
        1.60689471315750253e-02,
        -7.34616793626804987e-03,
        -1.62949242522678582e-03,
        8.92313902537002972e-04,
    ];
    pub(super) const COIF5_LO: [f64; 30] = [
        -9.60401011276789150e-08,
        -1.62379951720483349e-07,
        2.06122039857887835e-06,
        3.70072771133947962e-06,
        -2.12702216725156143e-05,
        -4.12198619242655010e-05,
        1.40356328123732431e-04,
        3.01857941668244730e-04,
        -6.37558926125881154e-04,
        -1.66162730392987882e-03,
        2.43157544253828862e-03,
        6.76152022062041693e-03,
        -9.15950733867616253e-03,
        -1.97583916009654650e-02,
        3.26747994670573486e-02,
        4.12875304721178338e-02,
        -1.05563151307337233e-01,
        -6.20377515749819530e-02,
        4.37982306659163323e-01,
        7.74293622860327435e-01,
        4.21571266730754346e-01,
        -5.20466702535547568e-02,
        -9.19215880600860874e-02,
        2.81697442705323535e-02,
        2.34083221189277831e-02,
        -1.01315848469002746e-02,
        -4.15931262757863931e-03,
        2.17829437784569473e-03,
        3.58577741161757678e-04,
        -2.12081862067494000e-04,
    ];

    // Exact 17-digit Sweldens lifting constants for the Cohen–Daubechies–Feauveau 9/7 wavelet.
    pub(super) const CDF97_ALPHA: f64 = -1.586_134_342_059_924;
    pub(super) const CDF97_BETA: f64 = -0.052_980_118_572_961;
    pub(super) const CDF97_GAMMA: f64 = 0.882_911_075_530_934;
    pub(super) const CDF97_DELTA: f64 = 0.443_506_852_043_971;
    pub(super) const CDF97_ZETA: f64 = 1.149_604_398_860_241_8;
    pub(super) const CDF97_INV_ZETA: f64 = 1.0 / CDF97_ZETA;
}

/// Supported discrete wavelet families for 1D, 2D, multi-level, and MODWT transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WaveletFamily {
    /// Haar wavelet (equivalent to `Daubechies(1)`).
    Haar,
    /// Orthogonal Daubechies family `dbN` with `N` vanishing moments (`1..=20`, filter length `2N`).
    Daubechies(usize),
    /// Least-asymmetric orthogonal Symlet family `symN` (`2..=10`, filter length `2N`).
    Symlet(usize),
    /// Near-symmetric orthogonal Coiflet family `coifN` (`1..=5`, filter length `6N`).
    Coiflet(usize),
    /// Biorthogonal Cohen–Daubechies–Feauveau 9/7 wavelet implemented via Sweldens' 4-step lifting.
    BiorCdf97,
}

/// Signal boundary extension mode for discrete wavelet transforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundaryMode {
    /// Symmetric reflection across signal boundaries (default).
    #[default]
    Symmetric,
    /// Periodic circular wrap-around (odd lengths repeat the final sample before decimation).
    Periodic,
    /// Zero-padding outside the finite signal support.
    Zero,
}

/// Single-level 1D Discrete Wavelet Transform coefficients produced by [`dwt_1d`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dwt1D<F> {
    /// Low-pass approximation coefficients.
    pub approx: Vec<F>,
    /// High-pass detail coefficients.
    pub detail: Vec<F>,
    /// Original 1D input signal length used to restore exact length in [`idwt_1d`].
    pub signal_len: usize,
}

/// Multi-level 1D Discrete Wavelet Transform decomposition produced by [`wavedec_1d`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Wavedec1D<F> {
    /// Coarsest-level approximation coefficients.
    pub approx: Vec<F>,
    /// Detail subbands ordered from finest (`details[0]`, level 1) to coarsest
    /// (`details[levels - 1]`).
    pub details: Vec<Vec<F>>,
    /// Input length entering each decomposition level (`level_lens[0]` is the original signal
    /// length) for exact inverse reconstruction via [`waverec_1d`].
    pub level_lens: Vec<usize>,
}

/// Single-level 2D separable Discrete Wavelet Transform coefficients produced by [`dwt_2d`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dwt2D<F> {
    /// Low-row, low-column approximation subband (row-major `subband_shape.0 * subband_shape.1`).
    pub ll: Vec<F>,
    /// Low-row, high-column vertical detail subband.
    pub lh: Vec<F>,
    /// High-row, low-column horizontal detail subband.
    pub hl: Vec<F>,
    /// High-row, high-column diagonal detail subband.
    pub hh: Vec<F>,
    /// Shape `(sub_rows, sub_cols)` of each of the four subbands.
    pub subband_shape: (usize, usize),
    /// Original 2D input image shape `(rows, cols)` for exact reconstruction via [`idwt_2d`].
    pub input_shape: (usize, usize),
}

/// Multi-level undecimated Maximal Overlap Discrete Wavelet Transform (`MODWT`) coefficients
/// produced by [`modwt_1d`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Modwt1D<F> {
    /// Coarsest-level scaling coefficients `V_J` (length `signal_len`).
    pub approx: Vec<F>,
    /// Wavelet detail bands ordered from finest (`details[0]` = `W_1`) to coarsest
    /// (`details[levels - 1]` = `W_J`), each of length `signal_len`.
    pub details: Vec<Vec<F>>,
    /// Original signal length `N`.
    pub signal_len: usize,
}

/// Analytic mother wavelet choices for the Continuous Wavelet Transform ([`cwt`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CwtWavelet {
    /// Analytic Morlet wavelet with dimensionless carrier frequency `omega0 > 0` (commonly `6.0`).
    Morlet {
        /// Central angular frequency parameter (`omega0 > 0`).
        omega0: f64,
    },
    /// Lilly–Olhede Generalized Morse wavelet parameterized by symmetry `gamma > 0` and
    /// compactness `beta > 0` (Airy Morse default is `gamma = 3.0, beta = 20.0`).
    GeneralizedMorse {
        /// Symmetry/family exponent (`gamma > 0`).
        gamma: f64,
        /// Time-bandwidth/decay exponent (`beta > 0`).
        beta: f64,
    },
    /// Analytic Paul wavelet of integer order `order >= 1` (commonly `4`).
    Paul {
        /// Wavelet order (`order >= 1`).
        order: usize,
    },
}

/// Continuous Wavelet Transform scalogram produced by [`cwt`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CwtReport<F> {
    /// Positive dimensionless scales evaluated (length `num_scales`).
    pub scales: Vec<F>,
    /// Equivalent physical peak frequencies in Hz corresponding to each scale (length `num_scales`).
    pub freqs_hz: Vec<F>,
    /// Row-major complex CWT coefficients (`num_scales * signal_len`).
    pub coefficients: Vec<Complex<F>>,
    /// Number of scales (rows).
    pub num_scales: usize,
    /// Input signal length in samples (columns).
    pub signal_len: usize,
}

impl<F> CwtReport<F> {
    /// Borrow the complex CWT coefficient row for scale index `idx` (`0 <= idx < self.num_scales`).
    #[must_use]
    #[inline]
    pub fn scale_row(&self, idx: usize) -> &[Complex<F>] {
        let off = idx * self.signal_len;
        &self.coefficients[off..off + self.signal_len]
    }
}

/// Synchrosqueezed Short-Time Fourier Transform (`SST`) result produced by
/// [`synchrosqueezed_stft`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SynchrosqueezedReport<F> {
    /// Non-negative bin frequencies in Hz (length `freq_bins = nfft / 2 + 1`).
    pub freqs: Vec<F>,
    /// Frame center times in seconds (length `num_frames`).
    pub times: Vec<F>,
    /// Row-major synchrosqueezed complex time-frequency representation (`num_frames * freq_bins`).
    pub sst: Vec<Complex<F>>,
    /// Row-major phase-centered Gaussian STFT (`num_frames * freq_bins`).
    pub stft: Vec<Complex<F>>,
    /// Number of time frames.
    pub num_frames: usize,
    /// Number of Hermitian frequency bins per frame (`nfft / 2 + 1`).
    pub freq_bins: usize,
    /// Original time-domain signal length in samples.
    pub signal_len: usize,
}

impl<F> SynchrosqueezedReport<F> {
    /// Borrow the synchrosqueezed spectrum of frame `frame_idx` (`0 <= frame_idx < self.num_frames`).
    #[must_use]
    #[inline]
    pub fn sst_frame(&self, frame_idx: usize) -> &[Complex<F>] {
        let off = frame_idx * self.freq_bins;
        &self.sst[off..off + self.freq_bins]
    }

    /// Borrow the Gaussian STFT spectrum of frame `frame_idx` (`0 <= frame_idx < self.num_frames`).
    #[must_use]
    #[inline]
    pub fn stft_frame(&self, frame_idx: usize) -> &[Complex<F>] {
        let off = frame_idx * self.freq_bins;
        &self.stft[off..off + self.freq_bins]
    }
}

/// Time-frequency reassigned spectrogram produced by [`reassigned_spectrogram`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReassignedReport<F> {
    /// Non-negative bin frequencies in Hz (length `freq_bins = nfft / 2 + 1`).
    pub freqs: Vec<F>,
    /// Frame center times in seconds (length `num_frames`).
    pub times: Vec<F>,
    /// Row-major reassigned squared-magnitude power grid (`num_frames * freq_bins`).
    pub power: Vec<F>,
    /// Number of time frames.
    pub num_frames: usize,
    /// Number of Hermitian frequency bins per frame (`nfft / 2 + 1`).
    pub freq_bins: usize,
}

impl<F> ReassignedReport<F> {
    /// Borrow the reassigned power spectrum of frame `frame_idx` (`0 <= frame_idx < self.num_frames`).
    #[must_use]
    #[inline]
    pub fn frame(&self, frame_idx: usize) -> &[F] {
        let off = frame_idx * self.freq_bins;
        &self.power[off..off + self.freq_bins]
    }
}

/// Look up the orthogonal scaling filter `h` (length `L`, even, `sum = sqrt(2)`, `||h||_2 = 1`)
/// for an orthogonal [`WaveletFamily`], returning `Ok(None)` for [`WaveletFamily::BiorCdf97`].
fn resolve_ortho_filter(family: WaveletFamily) -> Result<Option<&'static [f64]>, SpectralError> {
    match family {
        WaveletFamily::Haar => Ok(Some(&tables::DB1_LO)),
        WaveletFamily::Daubechies(order) => match order {
            1 => Ok(Some(&tables::DB1_LO)),
            2 => Ok(Some(&tables::DB2_LO)),
            3 => Ok(Some(&tables::DB3_LO)),
            4 => Ok(Some(&tables::DB4_LO)),
            5 => Ok(Some(&tables::DB5_LO)),
            6 => Ok(Some(&tables::DB6_LO)),
            7 => Ok(Some(&tables::DB7_LO)),
            8 => Ok(Some(&tables::DB8_LO)),
            9 => Ok(Some(&tables::DB9_LO)),
            10 => Ok(Some(&tables::DB10_LO)),
            11 => Ok(Some(&tables::DB11_LO)),
            12 => Ok(Some(&tables::DB12_LO)),
            13 => Ok(Some(&tables::DB13_LO)),
            14 => Ok(Some(&tables::DB14_LO)),
            15 => Ok(Some(&tables::DB15_LO)),
            16 => Ok(Some(&tables::DB16_LO)),
            17 => Ok(Some(&tables::DB17_LO)),
            18 => Ok(Some(&tables::DB18_LO)),
            19 => Ok(Some(&tables::DB19_LO)),
            20 => Ok(Some(&tables::DB20_LO)),
            _ => Err(SpectralError::InvalidParameter {
                message: format!("Daubechies wavelet order must be in 1..=20, got {order}"),
            }),
        },
        WaveletFamily::Symlet(order) => match order {
            2 => Ok(Some(&tables::SYM2_LO)),
            3 => Ok(Some(&tables::SYM3_LO)),
            4 => Ok(Some(&tables::SYM4_LO)),
            5 => Ok(Some(&tables::SYM5_LO)),
            6 => Ok(Some(&tables::SYM6_LO)),
            7 => Ok(Some(&tables::SYM7_LO)),
            8 => Ok(Some(&tables::SYM8_LO)),
            9 => Ok(Some(&tables::SYM9_LO)),
            10 => Ok(Some(&tables::SYM10_LO)),
            _ => Err(SpectralError::InvalidParameter {
                message: format!("Symlet wavelet order must be in 2..=10, got {order}"),
            }),
        },
        WaveletFamily::Coiflet(order) => match order {
            1 => Ok(Some(&tables::COIF1_LO)),
            2 => Ok(Some(&tables::COIF2_LO)),
            3 => Ok(Some(&tables::COIF3_LO)),
            4 => Ok(Some(&tables::COIF4_LO)),
            5 => Ok(Some(&tables::COIF5_LO)),
            _ => Err(SpectralError::InvalidParameter {
                message: format!("Coiflet wavelet order must be in 1..=5, got {order}"),
            }),
        },
        WaveletFamily::BiorCdf97 => Ok(None),
    }
}

/// Compute the QMF high-pass analysis filter `dec_hi[k] = (-1)^(k + 1) * h[L - 1 - k]`.
fn build_ortho_dec_hi(h: &[f64]) -> [f64; MAX_ORTHO_TAPS] {
    let l = h.len();
    let mut g = [0.0_f64; MAX_ORTHO_TAPS];

    for (k, slot) in g.iter_mut().enumerate().take(l) {
        let val = h[l - 1 - k];
        *slot = if k.is_multiple_of(2) { -val } else { val };
    }

    g
}

/// Subband length produced by a single-level 1D orthogonal DWT.
#[inline]
fn ortho_subband_len(signal_len: usize, filter_len: usize, mode: BoundaryMode) -> usize {
    match mode {
        BoundaryMode::Periodic => signal_len.div_ceil(2),
        BoundaryMode::Symmetric | BoundaryMode::Zero => (signal_len + filter_len - 1) / 2,
    }
}

/// Fetch an extended sample from `x` at signed index `idx` under `mode`.
#[inline]
fn sample_extended(x: &[f64], idx: isize, mode: BoundaryMode) -> f64 {
    let n = x.len();

    match mode {
        BoundaryMode::Zero => {
            if idx >= 0 && (idx as usize) < n {
                x[idx as usize]
            } else {
                0.0
            }
        }
        BoundaryMode::Symmetric => {
            let period = (2 * n) as isize;
            let r = idx.rem_euclid(period) as usize;
            let j = if r < n { r } else { 2 * n - 1 - r };
            x[j]
        }
        BoundaryMode::Periodic => {
            let n_pad = if n.is_multiple_of(2) { n } else { n + 1 };
            let r = idx.rem_euclid(n_pad as isize) as usize;
            if r < n { x[r] } else { x[n - 1] }
        }
    }
}

/// Single-level 1D forward orthogonal DWT operating in `f64`.
fn dwt_1d_ortho_f64(x: &[f64], h: &[f64], mode: BoundaryMode) -> (Vec<f64>, Vec<f64>) {
    let l = h.len();
    let g = build_ortho_dec_hi(h);
    let out_len = ortho_subband_len(x.len(), l, mode);

    let mut approx = Vec::with_capacity(out_len);
    let mut detail = Vec::with_capacity(out_len);

    for m in 0..out_len {
        let center = (2 * m + 1) as isize;
        let mut a = 0.0_f64;
        let mut d = 0.0_f64;

        for (k, (&hk, &gk)) in h.iter().zip(g.iter()).enumerate() {
            let sample = sample_extended(x, center - (k as isize), mode);
            a += hk * sample;
            d += gk * sample;
        }

        approx.push(a);
        detail.push(d);
    }

    (approx, detail)
}

/// Single-level 1D inverse orthogonal DWT operating in `f64`.
fn idwt_1d_ortho_f64(
    approx: &[f64],
    detail: &[f64],
    signal_len: usize,
    h: &[f64],
    mode: BoundaryMode,
) -> Result<Vec<f64>, SpectralError> {
    let l = h.len();
    let expected_m = ortho_subband_len(signal_len, l, mode);

    if approx.len() != expected_m {
        return Err(SpectralError::LengthMismatch {
            expected: expected_m,
            actual: approx.len(),
        });
    }

    if detail.len() != expected_m {
        return Err(SpectralError::LengthMismatch {
            expected: expected_m,
            actual: detail.len(),
        });
    }

    let mut out = Vec::with_capacity(signal_len);

    match mode {
        BoundaryMode::Periodic => {
            for t in 0..signal_len {
                let k_start = t & 1;
                let hi_sign = if k_start == 0 { 1.0 } else { -1.0 };
                let mut sum = 0.0_f64;
                let mut k = k_start;

                while k < l {
                    let m = ((t + l - 2 - k) / 2) % expected_m;
                    sum += h[l - 1 - k] * approx[m] + hi_sign * h[k] * detail[m];
                    k += 2;
                }

                out.push(sum);
            }
        }
        BoundaryMode::Symmetric | BoundaryMode::Zero => {
            for t in 0..signal_len {
                let k_start = t & 1;
                let hi_sign = if k_start == 0 { 1.0 } else { -1.0 };
                let mut sum = 0.0_f64;
                let mut k = k_start;

                while k < l {
                    let m = (t + l - 2 - k) / 2;
                    sum += h[l - 1 - k] * approx[m] + hi_sign * h[k] * detail[m];
                    k += 2;
                }

                out.push(sum);
            }
        }
    }

    Ok(out)
}

/// CDF 9/7 lifting predict step: `d[k] += coeff * (s[k] + s[k + 1])` with boundary handling.
fn cdf97_predict(s: &[f64], d: &mut [f64], coeff: f64, mode: BoundaryMode) {
    let ns = s.len();

    for (k, dk) in d.iter_mut().enumerate() {
        let s_left = s[k];
        let s_right = if k + 1 < ns {
            s[k + 1]
        } else {
            match mode {
                BoundaryMode::Symmetric => s[ns - 1],
                BoundaryMode::Periodic => s[0],
                BoundaryMode::Zero => 0.0,
            }
        };

        *dk += coeff * (s_left + s_right);
    }
}

/// CDF 9/7 lifting update step: `s[k] += coeff * (d[k - 1] + d[k])` with boundary handling.
fn cdf97_update(s: &mut [f64], d: &[f64], coeff: f64, mode: BoundaryMode) {
    let nd = d.len();
    if nd == 0 {
        return;
    }

    for (k, sk) in s.iter_mut().enumerate() {
        let d_left = if k > 0 {
            d[k - 1]
        } else {
            match mode {
                BoundaryMode::Symmetric => d[0],
                BoundaryMode::Periodic => d[nd - 1],
                BoundaryMode::Zero => 0.0,
            }
        };

        let d_right = if k < nd {
            d[k]
        } else {
            match mode {
                BoundaryMode::Symmetric => d[nd - 1],
                BoundaryMode::Periodic => d[0],
                BoundaryMode::Zero => 0.0,
            }
        };

        *sk += coeff * (d_left + d_right);
    }
}

/// Single-level 1D forward CDF 9/7 transform via Sweldens' 4-step lifting scheme.
fn dwt_1d_cdf97_f64(x: &[f64], mode: BoundaryMode) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let ns = n.div_ceil(2);
    let nd = n / 2;

    let mut s = Vec::with_capacity(ns);
    let mut d = Vec::with_capacity(nd);

    for k in 0..nd {
        s.push(x[2 * k]);
        d.push(x[2 * k + 1]);
    }

    if ns > nd {
        s.push(x[n - 1]);
    }

    cdf97_predict(&s, &mut d, tables::CDF97_ALPHA, mode);
    cdf97_update(&mut s, &d, tables::CDF97_BETA, mode);
    cdf97_predict(&s, &mut d, tables::CDF97_GAMMA, mode);
    cdf97_update(&mut s, &d, tables::CDF97_DELTA, mode);

    for sk in &mut s {
        *sk *= tables::CDF97_ZETA;
    }

    for dk in &mut d {
        *dk *= tables::CDF97_INV_ZETA;
    }

    (s, d)
}

/// Single-level 1D inverse CDF 9/7 transform via reversed Sweldens lifting steps.
fn idwt_1d_cdf97_f64(
    approx: &[f64],
    detail: &[f64],
    signal_len: usize,
    mode: BoundaryMode,
) -> Result<Vec<f64>, SpectralError> {
    let expected_ns = signal_len.div_ceil(2);
    let expected_nd = signal_len / 2;

    if approx.len() != expected_ns {
        return Err(SpectralError::LengthMismatch {
            expected: expected_ns,
            actual: approx.len(),
        });
    }

    if detail.len() != expected_nd {
        return Err(SpectralError::LengthMismatch {
            expected: expected_nd,
            actual: detail.len(),
        });
    }

    let mut s: Vec<f64> = approx.iter().map(|&v| v * tables::CDF97_INV_ZETA).collect();
    let mut d: Vec<f64> = detail.iter().map(|&v| v * tables::CDF97_ZETA).collect();

    cdf97_update(&mut s, &d, -tables::CDF97_DELTA, mode);
    cdf97_predict(&s, &mut d, -tables::CDF97_GAMMA, mode);
    cdf97_update(&mut s, &d, -tables::CDF97_BETA, mode);
    cdf97_predict(&s, &mut d, -tables::CDF97_ALPHA, mode);

    let mut out = Vec::with_capacity(signal_len);

    for k in 0..expected_nd {
        out.push(s[k]);
        out.push(d[k]);
    }

    if expected_ns > expected_nd {
        out.push(s[expected_ns - 1]);
    }

    Ok(out)
}

/// Dispatch single-level 1D forward DWT in `f64`.
fn dwt_1d_f64(
    x: &[f64],
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<(Vec<f64>, Vec<f64>), SpectralError> {
    if x.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "dwt_1d requires a non-empty input signal".into(),
        });
    }

    match resolve_ortho_filter(family)? {
        Some(h) => Ok(dwt_1d_ortho_f64(x, h, mode)),
        None => Ok(dwt_1d_cdf97_f64(x, mode)),
    }
}

/// Dispatch single-level 1D inverse DWT in `f64`.
fn idwt_1d_f64(
    approx: &[f64],
    detail: &[f64],
    signal_len: usize,
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Vec<f64>, SpectralError> {
    if signal_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "idwt_1d requires signal_len >= 1".into(),
        });
    }

    match resolve_ortho_filter(family)? {
        Some(h) => idwt_1d_ortho_f64(approx, detail, signal_len, h, mode),
        None => idwt_1d_cdf97_f64(approx, detail, signal_len, mode),
    }
}

/// Compute a single-level 1D Discrete Wavelet Transform of `signal`.
///
/// Supports orthogonal families (`Haar`, `Daubechies(1..=20)`, `Symlet(2..=10)`,
/// `Coiflet(1..=5)`) and the biorthogonal CDF 9/7 lifting wavelet (`BiorCdf97`) with
/// exact inverse reconstruction via [`idwt_1d`].
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty or the wavelet family
/// order is out of its supported range.
pub fn dwt_1d<F: Float>(
    signal: &[F],
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Dwt1D<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "dwt_1d requires a non-empty input signal".into(),
        });
    }

    let x64: Vec<f64> = signal.iter().map(|v| v.to_f64()).collect();
    let (approx64, detail64) = dwt_1d_f64(&x64, family, mode)?;

    Ok(Dwt1D {
        approx: approx64.into_iter().map(F::from_f64).collect(),
        detail: detail64.into_iter().map(F::from_f64).collect(),
        signal_len: signal.len(),
    })
}

/// Reconstruct a 1D signal from single-level [`Dwt1D`] approximation and detail coefficients.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dwt.signal_len == 0` or the wavelet family
/// order is out of range, or [`SpectralError::LengthMismatch`] if `dwt.approx` or `dwt.detail`
/// does not match the expected subband length for `dwt.signal_len`, `family`, and `mode`.
pub fn idwt_1d<F: Float>(
    dwt: &Dwt1D<F>,
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Vec<F>, SpectralError> {
    let approx64: Vec<f64> = dwt.approx.iter().map(|v| v.to_f64()).collect();
    let detail64: Vec<f64> = dwt.detail.iter().map(|v| v.to_f64()).collect();

    let rec64 = idwt_1d_f64(&approx64, &detail64, dwt.signal_len, family, mode)?;

    Ok(rec64.into_iter().map(F::from_f64).collect())
}

/// Compute a multi-level 1D Discrete Wavelet Transform decomposition of `signal`.
///
/// Detail bands are stored from finest (`details[0]`, level 1) to coarsest
/// (`details[levels - 1]`), paired with the coarsest approximation in `approx`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, `levels == 0`, or the
/// wavelet family order is out of its supported range.
pub fn wavedec_1d<F: Float>(
    signal: &[F],
    family: WaveletFamily,
    mode: BoundaryMode,
    levels: usize,
) -> Result<Wavedec1D<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "wavedec_1d requires a non-empty input signal".into(),
        });
    }

    if levels == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "wavedec_1d requires levels >= 1".into(),
        });
    }

    // Validate wavelet family upfront before allocating level buffers.
    let _ = resolve_ortho_filter(family)?;

    let mut cur: Vec<f64> = signal.iter().map(|v| v.to_f64()).collect();
    let mut details = Vec::with_capacity(levels);
    let mut level_lens = Vec::with_capacity(levels);

    for _ in 0..levels {
        level_lens.push(cur.len());

        let (approx, detail) = dwt_1d_f64(&cur, family, mode)?;
        details.push(detail.into_iter().map(F::from_f64).collect());
        cur = approx;
    }

    Ok(Wavedec1D {
        approx: cur.into_iter().map(F::from_f64).collect(),
        details,
        level_lens,
    })
}

/// Reconstruct a 1D signal from a multi-level [`Wavedec1D`] decomposition.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dec.details` is empty, any recorded level
/// length is zero, or the wavelet family order is out of range, or
/// [`SpectralError::LengthMismatch`] if `dec.details.len() != dec.level_lens.len()` or any
/// subband length is inconsistent with its target level length.
pub fn waverec_1d<F: Float>(
    dec: &Wavedec1D<F>,
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Vec<F>, SpectralError> {
    if dec.details.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "waverec_1d requires at least one decomposition level".into(),
        });
    }

    if dec.details.len() != dec.level_lens.len() {
        return Err(SpectralError::LengthMismatch {
            expected: dec.details.len(),
            actual: dec.level_lens.len(),
        });
    }

    let _ = resolve_ortho_filter(family)?;

    let mut cur: Vec<f64> = dec.approx.iter().map(|v| v.to_f64()).collect();

    for level in (0..dec.details.len()).rev() {
        let detail64: Vec<f64> = dec.details[level].iter().map(|v| v.to_f64()).collect();
        cur = idwt_1d_f64(&cur, &detail64, dec.level_lens[level], family, mode)?;
    }

    Ok(cur.into_iter().map(F::from_f64).collect())
}

/// Pair of `(padded_shape, subband_shape)` for a 2D separable DWT.
type Dwt2DShapes = ((usize, usize), (usize, usize));

/// Effective padded 2D dimensions and subband shape for a 2D separable DWT.
fn dwt_2d_shapes(
    input_shape: (usize, usize),
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Dwt2DShapes, SpectralError> {
    let (rows, cols) = input_shape;

    if rows == 0 || cols == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "2D DWT requires non-zero rows and cols".into(),
        });
    }

    match resolve_ortho_filter(family)? {
        Some(h) => {
            let sub_rows = ortho_subband_len(rows, h.len(), mode);
            let sub_cols = ortho_subband_len(cols, h.len(), mode);
            Ok(((rows, cols), (sub_rows, sub_cols)))
        }
        None => {
            // Pad odd dimensions by 1 sample so all four CDF 9/7 subbands share one shape.
            let rows_eff = if rows.is_multiple_of(2) {
                rows
            } else {
                rows + 1
            };
            let cols_eff = if cols.is_multiple_of(2) {
                cols
            } else {
                cols + 1
            };
            Ok(((rows_eff, cols_eff), (rows_eff / 2, cols_eff / 2)))
        }
    }
}

/// Compute a single-level 2D separable Discrete Wavelet Transform of a row-major `image`.
///
/// The transform applies a 1D DWT along every row (axis 1) followed by a 1D DWT along every
/// column (axis 0), yielding four equal-shaped subbands (`ll`, `lh`, `hl`, `hh`).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if either dimension in `shape` is zero, the
/// image size overflows `usize`, or the wavelet family order is out of range, or
/// [`SpectralError::LengthMismatch`] if `image.len() != shape.0 * shape.1`.
pub fn dwt_2d<F: Float>(
    image: &[F],
    shape: (usize, usize),
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Dwt2D<F>, SpectralError> {
    let (rows, cols) = shape;
    let ((rows_eff, cols_eff), (sub_rows, sub_cols)) = dwt_2d_shapes(shape, family, mode)?;

    let expected_len = rows
        .checked_mul(cols)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "2D DWT image dimensions overflow usize".into(),
        })?;

    if image.len() != expected_len {
        return Err(SpectralError::LengthMismatch {
            expected: expected_len,
            actual: image.len(),
        });
    }

    let mut row_lo = vec![0.0_f64; rows_eff * sub_cols];
    let mut row_hi = vec![0.0_f64; rows_eff * sub_cols];
    let mut row_buf = vec![0.0_f64; cols_eff];

    for r in 0..rows {
        let src = &image[r * cols..(r + 1) * cols];
        for (dst, &v) in row_buf.iter_mut().zip(src.iter()) {
            *dst = v.to_f64();
        }

        if cols_eff > cols {
            row_buf[cols] = match mode {
                BoundaryMode::Zero => 0.0,
                BoundaryMode::Symmetric | BoundaryMode::Periodic => row_buf[cols - 1],
            };
        }

        let (lo, hi) = dwt_1d_f64(&row_buf, family, mode)?;
        row_lo[r * sub_cols..(r + 1) * sub_cols].copy_from_slice(&lo);
        row_hi[r * sub_cols..(r + 1) * sub_cols].copy_from_slice(&hi);
    }

    if rows_eff > rows {
        let last_off = (rows - 1) * sub_cols;
        let pad_off = rows * sub_cols;

        match mode {
            BoundaryMode::Zero => {}
            BoundaryMode::Symmetric | BoundaryMode::Periodic => {
                row_lo.copy_within(last_off..last_off + sub_cols, pad_off);
                row_hi.copy_within(last_off..last_off + sub_cols, pad_off);
            }
        }
    }

    let sub_len = sub_rows * sub_cols;
    let mut ll = vec![0.0_f64; sub_len];
    let mut lh = vec![0.0_f64; sub_len];
    let mut hl = vec![0.0_f64; sub_len];
    let mut hh = vec![0.0_f64; sub_len];
    let mut col_buf = vec![0.0_f64; rows_eff];

    for c in 0..sub_cols {
        for (r, slot) in col_buf.iter_mut().enumerate() {
            *slot = row_lo[r * sub_cols + c];
        }

        let (c_ll, c_hl) = dwt_1d_f64(&col_buf, family, mode)?;

        for (r, (&lo_v, &hi_v)) in c_ll.iter().zip(c_hl.iter()).enumerate() {
            ll[r * sub_cols + c] = lo_v;
            hl[r * sub_cols + c] = hi_v;
        }

        for (r, slot) in col_buf.iter_mut().enumerate() {
            *slot = row_hi[r * sub_cols + c];
        }

        let (c_lh, c_hh) = dwt_1d_f64(&col_buf, family, mode)?;

        for (r, (&lo_v, &hi_v)) in c_lh.iter().zip(c_hh.iter()).enumerate() {
            lh[r * sub_cols + c] = lo_v;
            hh[r * sub_cols + c] = hi_v;
        }
    }

    Ok(Dwt2D {
        ll: ll.into_iter().map(F::from_f64).collect(),
        lh: lh.into_iter().map(F::from_f64).collect(),
        hl: hl.into_iter().map(F::from_f64).collect(),
        hh: hh.into_iter().map(F::from_f64).collect(),
        subband_shape: (sub_rows, sub_cols),
        input_shape: shape,
    })
}

/// Reconstruct a row-major 2D image from a single-level [`Dwt2D`] decomposition.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dwt.input_shape` has a zero dimension,
/// `dwt.subband_shape` does not match the expected shape for `dwt.input_shape`, `family`, and
/// `mode`, or the wavelet family order is out of range, or [`SpectralError::LengthMismatch`]
/// if any of `ll`, `lh`, `hl`, or `hh` does not match `subband_shape.0 * subband_shape.1`.
pub fn idwt_2d<F: Float>(
    dwt: &Dwt2D<F>,
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Vec<F>, SpectralError> {
    let (rows, cols) = dwt.input_shape;
    let ((rows_eff, cols_eff), expected_sub) = dwt_2d_shapes(dwt.input_shape, family, mode)?;

    if dwt.subband_shape != expected_sub {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "expected 2D DWT subband_shape {expected_sub:?}, got {:?}",
                dwt.subband_shape
            ),
        });
    }

    let (sub_rows, sub_cols) = expected_sub;
    let expected_sub_len = sub_rows * sub_cols;

    for band_len in [dwt.ll.len(), dwt.lh.len(), dwt.hl.len(), dwt.hh.len()] {
        if band_len != expected_sub_len {
            return Err(SpectralError::LengthMismatch {
                expected: expected_sub_len,
                actual: band_len,
            });
        }
    }

    let mut row_lo = vec![0.0_f64; rows_eff * sub_cols];
    let mut row_hi = vec![0.0_f64; rows_eff * sub_cols];
    let mut col_a = vec![0.0_f64; sub_rows];
    let mut col_d = vec![0.0_f64; sub_rows];

    for c in 0..sub_cols {
        for (r, (dst_a, dst_d)) in col_a.iter_mut().zip(col_d.iter_mut()).enumerate() {
            *dst_a = dwt.ll[r * sub_cols + c].to_f64();
            *dst_d = dwt.hl[r * sub_cols + c].to_f64();
        }

        let rec_lo = idwt_1d_f64(&col_a, &col_d, rows_eff, family, mode)?;

        for (r, &v) in rec_lo.iter().enumerate() {
            row_lo[r * sub_cols + c] = v;
        }

        for (r, (dst_a, dst_d)) in col_a.iter_mut().zip(col_d.iter_mut()).enumerate() {
            *dst_a = dwt.lh[r * sub_cols + c].to_f64();
            *dst_d = dwt.hh[r * sub_cols + c].to_f64();
        }

        let rec_hi = idwt_1d_f64(&col_a, &col_d, rows_eff, family, mode)?;

        for (r, &v) in rec_hi.iter().enumerate() {
            row_hi[r * sub_cols + c] = v;
        }
    }

    let mut out = Vec::with_capacity(rows * cols);

    for r in 0..rows {
        let lo = &row_lo[r * sub_cols..(r + 1) * sub_cols];
        let hi = &row_hi[r * sub_cols..(r + 1) * sub_cols];
        let rec_row = idwt_1d_f64(lo, hi, cols_eff, family, mode)?;

        for &v in &rec_row[..cols] {
            out.push(F::from_f64(v));
        }
    }

    Ok(out)
}

/// Resolve the orthogonal scaling filter required by MODWT, rejecting biorthogonal families.
fn resolve_modwt_filter(family: WaveletFamily) -> Result<&'static [f64], SpectralError> {
    match resolve_ortho_filter(family)? {
        Some(h) => Ok(h),
        None => Err(SpectralError::InvalidParameter {
            message:
                "MODWT requires an orthogonal wavelet family (Haar, Daubechies, Symlet, or Coiflet)"
                    .into(),
        }),
    }
}

/// Build rescaled MODWT scaling and wavelet filters `(h_tilde, g_tilde) = (h, g) / sqrt(2)`.
fn build_modwt_filters(h: &[f64]) -> ([f64; MAX_ORTHO_TAPS], [f64; MAX_ORTHO_TAPS]) {
    let g_raw = build_ortho_dec_hi(h);
    let mut h_tilde = [0.0_f64; MAX_ORTHO_TAPS];
    let mut g_tilde = [0.0_f64; MAX_ORTHO_TAPS];

    for ((ht, gt), (&hk, &gk)) in h_tilde
        .iter_mut()
        .zip(g_tilde.iter_mut())
        .zip(h.iter().zip(g_raw.iter()))
    {
        *ht = hk * FRAC_1_SQRT_2;
        *gt = gk * FRAC_1_SQRT_2;
    }

    (h_tilde, g_tilde)
}

/// Compute a multi-level undecimated Maximal Overlap Discrete Wavelet Transform (`MODWT`)
/// using circular à-trous filtering.
///
/// Uses rescaled filters `h_tilde = h / sqrt(2)` and `g_tilde = g / sqrt(2)` at dyadic stride
/// `2^(j - 1)` for level `j = 1..=levels`, preserving signal energy exactly
/// (`||x||^2 = ||V_J||^2 + sum_j ||W_j||^2`) and inverting exactly via [`imodwt_1d`].
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, `levels == 0`, `family`
/// is biorthogonal ([`WaveletFamily::BiorCdf97`]), or the wavelet family order is out of range.
pub fn modwt_1d<F: Float>(
    signal: &[F],
    family: WaveletFamily,
    levels: usize,
) -> Result<Modwt1D<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "modwt_1d requires a non-empty input signal".into(),
        });
    }

    if levels == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "modwt_1d requires levels >= 1".into(),
        });
    }

    let h = resolve_modwt_filter(family)?;
    let l = h.len();
    let (h_tilde, g_tilde) = build_modwt_filters(h);

    let n = signal.len();
    let mut v_cur: Vec<f64> = signal.iter().map(|v| v.to_f64()).collect();
    let mut v_next = vec![0.0_f64; n];
    let mut details = Vec::with_capacity(levels);
    let mut stride = 1 % n;

    for _ in 0..levels {
        let mut w_level = Vec::with_capacity(n);

        for (t, v_out) in v_next.iter_mut().enumerate() {
            let mut v_sum = 0.0_f64;
            let mut w_sum = 0.0_f64;
            let mut offset = 0usize;

            for (&hk, &gk) in h_tilde[..l].iter().zip(g_tilde[..l].iter()) {
                let idx = if t >= offset {
                    t - offset
                } else {
                    t + n - offset
                };
                let sample = v_cur[idx];

                v_sum += hk * sample;
                w_sum += gk * sample;

                offset += stride;
                if offset >= n {
                    offset -= n;
                }
            }

            *v_out = v_sum;
            w_level.push(F::from_f64(w_sum));
        }

        details.push(w_level);
        core::mem::swap(&mut v_cur, &mut v_next);

        stride = (stride * 2) % n;
    }

    Ok(Modwt1D {
        approx: v_cur.into_iter().map(F::from_f64).collect(),
        details,
        signal_len: n,
    })
}

/// Reconstruct a 1D signal from a multi-level [`Modwt1D`] decomposition.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dec.signal_len == 0`, `dec.details` is
/// empty, `family` is biorthogonal ([`WaveletFamily::BiorCdf97`]), or the wavelet family order
/// is out of range, or [`SpectralError::LengthMismatch`] if `dec.approx` or any band in
/// `dec.details` does not have length `dec.signal_len`.
pub fn imodwt_1d<F: Float>(
    dec: &Modwt1D<F>,
    family: WaveletFamily,
) -> Result<Vec<F>, SpectralError> {
    let n = dec.signal_len;

    if n == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "imodwt_1d requires signal_len >= 1".into(),
        });
    }

    if dec.details.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "imodwt_1d requires at least one decomposition level".into(),
        });
    }

    if dec.approx.len() != n {
        return Err(SpectralError::LengthMismatch {
            expected: n,
            actual: dec.approx.len(),
        });
    }

    for detail in &dec.details {
        if detail.len() != n {
            return Err(SpectralError::LengthMismatch {
                expected: n,
                actual: detail.len(),
            });
        }
    }

    let h = resolve_modwt_filter(family)?;
    let l = h.len();
    let (h_tilde, g_tilde) = build_modwt_filters(h);

    let levels = dec.details.len();
    let mut strides = Vec::with_capacity(levels);
    let mut s = 1 % n;

    for _ in 0..levels {
        strides.push(s);
        s = (s * 2) % n;
    }

    let mut v_cur: Vec<f64> = dec.approx.iter().map(|v| v.to_f64()).collect();
    let mut v_prev = vec![0.0_f64; n];

    for level in (0..levels).rev() {
        let stride = strides[level];
        let w_band = &dec.details[level];

        for (t, v_out) in v_prev.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            let mut offset = 0usize;

            for (&hk, &gk) in h_tilde[..l].iter().zip(g_tilde[..l].iter()) {
                let idx = if t + offset < n {
                    t + offset
                } else {
                    t + offset - n
                };

                sum += hk * v_cur[idx] + gk * w_band[idx].to_f64();

                offset += stride;
                if offset >= n {
                    offset -= n;
                }
            }

            *v_out = sum;
        }

        core::mem::swap(&mut v_cur, &mut v_prev);
    }

    Ok(v_cur.into_iter().map(F::from_f64).collect())
}

/// Find the exact peak angular frequency of the admissibility-corrected analytic Morlet wavelet
/// `exp(-0.5 * (u - omega0)^2) * (1 - exp(-u * omega0))` by solving `u * (1 - exp(-u * omega0)) = omega0`.
fn morlet_peak_omega(omega0: f64) -> f64 {
    if omega0 >= 7.0 {
        return omega0;
    }

    let mut u = if omega0 > 1.0 { omega0 } else { 1.0 };

    for _ in 0..16 {
        let p = u * omega0;
        let e = Elementary::exp(-p);
        let f = u * (1.0 - e) - omega0;
        let df = 1.0 + (p - 1.0) * e;

        if df == 0.0 {
            break;
        }

        let step = f / df;
        u -= step;

        if step.abs() <= 1e-15 * u.abs().max(1.0) {
            break;
        }
    }

    u
}

/// Evaluate the admissibility-corrected analytic Morlet frequency response normalized to peak `2.0`.
#[inline]
fn eval_morlet(u: f64, omega0: f64, peak_inv: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }

    let diff = u - omega0;
    let gauss = Elementary::exp(-0.5 * diff * diff);
    let adm = -Elementary::exp_m1(-u * omega0);

    2.0 * gauss * adm * peak_inv
}

/// Evaluate the Lilly–Olhede Generalized Morse (or Paul when `gamma = 1`, `beta = order`)
/// frequency response in log-space, normalized to exact peak `2.0` at `u = omega_peak`.
#[inline]
fn eval_morse(u: f64, gamma: f64, beta: f64, omega_peak: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }

    let ln_r = Elementary::ln(u / omega_peak);
    let gamma_ln_r = gamma * ln_r;

    if gamma_ln_r > 700.0 {
        return 0.0;
    }

    let y_minus_1 = Elementary::exp_m1(gamma_ln_r);
    let exponent = beta * ln_r - (beta / gamma) * y_minus_1;

    if exponent < -750.0 {
        0.0
    } else {
        2.0 * Elementary::exp(exponent)
    }
}

/// Compute the Continuous Wavelet Transform (`CWT`) of `signal` over `scales` via FFT.
///
/// Evaluates the analytic frequency-domain daughter wavelets `psi_hat*(s * omega)` using the
/// Lilly–Olhede L1 convention (peak frequency response `2.0` so a real cosine `A cos(2*pi*f*t)`
/// yields analytic ridge magnitude `A` without scale bias) and maps each scale `s` to its
/// equivalent peak frequency `omega_peak / (2 * pi * s) * sample_rate_hz`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` or `scales` is empty,
/// `sample_rate_hz` is non-positive or non-finite, any scale is non-positive or non-finite,
/// or any [`CwtWavelet`] parameter is out of domain, or [`SpectralError::Fft`] if the
/// underlying FFT fails.
pub fn cwt<F: Float>(
    signal: &[F],
    scales: &[F],
    sample_rate_hz: F,
    wavelet: CwtWavelet,
) -> Result<CwtReport<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "cwt requires a non-empty input signal".into(),
        });
    }

    if scales.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "cwt requires at least one scale".into(),
        });
    }

    let fs = sample_rate_hz.to_f64();
    if !fs.is_finite() || fs <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "cwt sample_rate_hz must be positive and finite".into(),
        });
    }

    let mut scales64 = Vec::with_capacity(scales.len());
    for &s in scales {
        let sv = s.to_f64();
        if !sv.is_finite() || sv <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "cwt scales must all be positive and finite".into(),
            });
        }
        scales64.push(sv);
    }

    let (omega_peak, morlet_peak_inv) = match wavelet {
        CwtWavelet::Morlet { omega0 } => {
            if !omega0.is_finite() || omega0 <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "Morlet omega0 must be positive and finite".into(),
                });
            }

            let u_peak = morlet_peak_omega(omega0);
            let diff = u_peak - omega0;
            let raw_peak =
                Elementary::exp(-0.5 * diff * diff) * (-Elementary::exp_m1(-u_peak * omega0));

            (u_peak, 1.0 / raw_peak)
        }
        CwtWavelet::GeneralizedMorse { gamma, beta } => {
            if !gamma.is_finite() || gamma <= 0.0 || !beta.is_finite() || beta <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "GeneralizedMorse gamma and beta must be positive and finite".into(),
                });
            }

            (Elementary::powf(beta / gamma, 1.0 / gamma), 1.0)
        }
        CwtWavelet::Paul { order } => {
            if order == 0 {
                return Err(SpectralError::InvalidParameter {
                    message: "Paul wavelet order must be at least 1".into(),
                });
            }

            (order as f64, 1.0)
        }
    };

    let n = signal.len();
    let num_scales = scales.len();
    let plan = FftPlan::<f64>::new(n)?;
    let mut mem = MemBuffer::new(plan.scratch_req());

    let mut signal_fft: Vec<Complex64> = signal
        .iter()
        .map(|v| Complex64::new(v.to_f64(), 0.0))
        .collect();
    plan.forward_with_stack(&mut signal_fft, MemStack::new(&mut mem))?;

    let pos_end = n / 2;
    let d_omega = TAU / (n as f64);

    let mut freqs_hz = Vec::with_capacity(num_scales);
    let mut coefficients = Vec::with_capacity(num_scales * n);
    let mut work = vec![Complex64::ZERO; n];

    for &s in &scales64 {
        freqs_hz.push(F::from_f64(omega_peak / (TAU * s) * fs));

        work[0] = Complex64::ZERO;

        for (k, (dst, &xk)) in work
            .iter_mut()
            .zip(signal_fft.iter())
            .enumerate()
            .skip(1)
            .take(pos_end)
        {
            let u = s * (k as f64) * d_omega;
            let psi = match wavelet {
                CwtWavelet::Morlet { omega0 } => eval_morlet(u, omega0, morlet_peak_inv),
                CwtWavelet::GeneralizedMorse { gamma, beta } => {
                    eval_morse(u, gamma, beta, omega_peak)
                }
                CwtWavelet::Paul { order } => eval_morse(u, 1.0, order as f64, omega_peak),
            };

            *dst = Complex64::new(xk.re * psi, xk.im * psi);
        }

        if pos_end + 1 < n {
            work[pos_end + 1..].fill(Complex64::ZERO);
        }

        plan.inverse_normalized_with_stack(&mut work, MemStack::new(&mut mem))?;

        for &z in &work {
            coefficients.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
        }
    }

    Ok(CwtReport {
        scales: scales.to_vec(),
        freqs_hz,
        coefficients,
        num_scales,
        signal_len: n,
    })
}

/// Shared parameter validation and grid setup for Gaussian-window STFT reassignment methods.
struct ReassignSetup {
    nfft: usize,
    freq_bins: usize,
    pad: usize,
    num_frames: usize,
    tau_center: f64,
    sigma: f64,
    fs: f64,
    thresh: f64,
}

fn validate_reassign_params<F: Float>(
    signal_len: usize,
    sample_rate_hz: F,
    window_len: usize,
    hop_len: usize,
    nfft: Option<usize>,
    threshold: F,
) -> Result<ReassignSetup, SpectralError> {
    if signal_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "input signal must be non-empty".into(),
        });
    }

    let fs = sample_rate_hz.to_f64();
    if !fs.is_finite() || fs <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    if window_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "window_len must be at least 1".into(),
        });
    }

    if hop_len == 0 || hop_len > window_len {
        return Err(SpectralError::InvalidParameter {
            message: "hop_len must satisfy 1 <= hop_len <= window_len".into(),
        });
    }

    let nfft_val = nfft.unwrap_or(window_len);
    if nfft_val < window_len {
        return Err(SpectralError::InvalidParameter {
            message: "nfft must be >= window_len".into(),
        });
    }

    let thresh = threshold.to_f64();
    if !thresh.is_finite() || thresh < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "threshold must be finite and non-negative".into(),
        });
    }

    let pad = window_len / 2;
    let padded_len = signal_len + 2 * pad;
    let num_frames = if padded_len <= window_len {
        1
    } else {
        (padded_len - window_len).div_ceil(hop_len) + 1
    };

    Ok(ReassignSetup {
        nfft: nfft_val,
        freq_bins: nfft_val / 2 + 1,
        pad,
        num_frames,
        tau_center: 0.5 * ((window_len - 1) as f64),
        sigma: (window_len as f64) / 6.0,
        fs,
        thresh,
    })
}

/// Compute the Synchrosqueezed Short-Time Fourier Transform (`SST`) of `signal`.
///
/// Uses a smooth Gaussian analysis window `g(t) = exp(-t^2 / (2 * sigma^2))` with
/// `sigma = window_len / 6` and its exact analytic derivative `g'(t) = -(t / sigma^2) * g(t)`.
/// For every time-frequency bin with `|S_g(m, k)| > threshold`, estimates the instantaneous
/// frequency `f_hat = f_k - (fs / (2 * pi)) * Im(S_{g'}(m, k) / S_g(m, k))` and squeezes the
/// phase-centered STFT coefficient into the nearest frequency bin `round(f_hat / df)`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, `sample_rate_hz` is
/// non-positive or non-finite, `window_len == 0`, `hop_len == 0 || hop_len > window_len`,
/// `nfft < window_len`, or `threshold` is negative or non-finite, or [`SpectralError::Fft`]
/// if the underlying FFT fails.
pub fn synchrosqueezed_stft<F: Float>(
    signal: &[F],
    sample_rate_hz: F,
    window_len: usize,
    hop_len: usize,
    nfft: Option<usize>,
    threshold: F,
) -> Result<SynchrosqueezedReport<F>, SpectralError> {
    let setup = validate_reassign_params(
        signal.len(),
        sample_rate_hz,
        window_len,
        hop_len,
        nfft,
        threshold,
    )?;

    let inv_sigma_sq = 1.0 / (setup.sigma * setup.sigma);
    let mut g_win = Vec::with_capacity(window_len);
    let mut dg_win = Vec::with_capacity(window_len);

    for i in 0..window_len {
        let tau = (i as f64) - setup.tau_center;
        let g = Elementary::exp(-0.5 * tau * tau * inv_sigma_sq);

        g_win.push(g);
        dg_win.push(-tau * inv_sigma_sq * g);
    }

    // Phase-centering factors `exp(+i * 2*pi*k * tau_center / nfft)` align neighboring bins
    // in phase so synchrosqueezed accumulation sums constructively.
    let mut center_phase = Vec::with_capacity(setup.freq_bins);
    for k in 0..setup.freq_bins {
        let angle = TAU * (k as f64) * setup.tau_center / (setup.nfft as f64);
        let (s, c) = Elementary::sin_cos(angle);
        center_phase.push(Complex64::new(c, s));
    }

    let rfft = RfftPlan::<f64>::new(setup.nfft)?;
    let mut mem = MemBuffer::new(rfft.forward_scratch_req());

    let mut frame_g = vec![0.0_f64; setup.nfft];
    let mut frame_dg = vec![0.0_f64; setup.nfft];
    let mut spec_g = vec![Complex64::ZERO; setup.freq_bins];
    let mut spec_dg = vec![Complex64::ZERO; setup.freq_bins];

    let total_bins = setup.num_frames * setup.freq_bins;
    let mut stft_out = vec![Complex::new(F::ZERO, F::ZERO); total_bins];
    let mut sst64 = vec![Complex64::ZERO; total_bins];
    let nfft_over_tau = (setup.nfft as f64) / TAU;
    let max_bin_f = setup.freq_bins as f64;

    for m in 0..setup.num_frames {
        let start = m * hop_len;
        frame_g.fill(0.0);
        frame_dg.fill(0.0);

        for (i, ((dst_g, dst_dg), (&gw, &dgw))) in frame_g
            .iter_mut()
            .zip(frame_dg.iter_mut())
            .zip(g_win.iter().zip(dg_win.iter()))
            .enumerate()
        {
            let p_idx = start + i;
            let sample = if p_idx >= setup.pad && (p_idx - setup.pad) < signal.len() {
                signal[p_idx - setup.pad].to_f64()
            } else {
                0.0
            };

            *dst_g = sample * gw;
            *dst_dg = sample * dgw;
        }

        rfft.forward_with_stack(&frame_g, &mut spec_g, MemStack::new(&mut mem))?;
        rfft.forward_with_stack(&frame_dg, &mut spec_dg, MemStack::new(&mut mem))?;

        let row_off = m * setup.freq_bins;

        for k in 0..setup.freq_bins {
            let sg = spec_g[k];
            let ph = center_phase[k];
            let vg = Complex64::new(sg.re * ph.re - sg.im * ph.im, sg.re * ph.im + sg.im * ph.re);

            stft_out[row_off + k] = Complex::new(F::from_f64(vg.re), F::from_f64(vg.im));

            let mag_sq = sg.re * sg.re + sg.im * sg.im;
            if mag_sq <= 0.0 || Elementary::sqrt(mag_sq) <= setup.thresh {
                continue;
            }

            let sdg = spec_dg[k];
            let im_ratio = (sdg.im * sg.re - sdg.re * sg.im) / mag_sq;
            let k_hat_f = (k as f64) - nfft_over_tau * im_ratio;

            if k_hat_f.is_finite() {
                let k_hat_r = Float::round(k_hat_f);

                if k_hat_r >= 0.0 && k_hat_r < max_bin_f {
                    let dst = &mut sst64[row_off + (k_hat_r as usize)];
                    dst.re += vg.re;
                    dst.im += vg.im;
                }
            }
        }
    }

    let df = setup.fs / (setup.nfft as f64);
    let freqs: Vec<F> = (0..setup.freq_bins)
        .map(|k| F::from_f64((k as f64) * df))
        .collect();

    let times: Vec<F> = (0..setup.num_frames)
        .map(|m| {
            let center_sample = ((m * hop_len) as f64) + setup.tau_center - (setup.pad as f64);
            F::from_f64(center_sample / setup.fs)
        })
        .collect();

    let sst: Vec<Complex<F>> = sst64
        .into_iter()
        .map(|z| Complex::new(F::from_f64(z.re), F::from_f64(z.im)))
        .collect();

    Ok(SynchrosqueezedReport {
        freqs,
        times,
        sst,
        stft: stft_out,
        num_frames: setup.num_frames,
        freq_bins: setup.freq_bins,
        signal_len: signal.len(),
    })
}

/// Compute the 2D time-frequency reassigned spectrogram of `signal`.
///
/// Evaluates the Gaussian STFT `S_g` together with the time-ramped STFT `S_{t g}` (and the
/// Gaussian derivative STFT `S_{g'} = -(1 / sigma^2) * S_{t g}`) to estimate both reassigned
/// frequency `f_hat = f_k - (fs / (2 * pi)) * Im(S_{g'} / S_g)` and reassigned time
/// `t_hat = t_m + (1 / fs) * Re(S_{t g} / S_g)`, scattering power `|S_g(m, k)|^2` onto the
/// sharpened `(m_hat, k_hat)` bin whenever `|S_g(m, k)| > threshold`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, `sample_rate_hz` is
/// non-positive or non-finite, `window_len == 0`, `hop_len == 0 || hop_len > window_len`,
/// `nfft < window_len`, or `threshold` is negative or non-finite, or [`SpectralError::Fft`]
/// if the underlying FFT fails.
pub fn reassigned_spectrogram<F: Float>(
    signal: &[F],
    sample_rate_hz: F,
    window_len: usize,
    hop_len: usize,
    nfft: Option<usize>,
    threshold: F,
) -> Result<ReassignedReport<F>, SpectralError> {
    let setup = validate_reassign_params(
        signal.len(),
        sample_rate_hz,
        window_len,
        hop_len,
        nfft,
        threshold,
    )?;

    let inv_sigma_sq = 1.0 / (setup.sigma * setup.sigma);
    let mut g_win = Vec::with_capacity(window_len);
    let mut tg_win = Vec::with_capacity(window_len);

    for i in 0..window_len {
        let tau = (i as f64) - setup.tau_center;
        let g = Elementary::exp(-0.5 * tau * tau * inv_sigma_sq);

        g_win.push(g);
        tg_win.push(tau * g);
    }

    let rfft = RfftPlan::<f64>::new(setup.nfft)?;
    let mut mem = MemBuffer::new(rfft.forward_scratch_req());

    let mut frame_g = vec![0.0_f64; setup.nfft];
    let mut frame_tg = vec![0.0_f64; setup.nfft];
    let mut spec_g = vec![Complex64::ZERO; setup.freq_bins];
    let mut spec_tg = vec![Complex64::ZERO; setup.freq_bins];

    let mut power64 = vec![0.0_f64; setup.num_frames * setup.freq_bins];
    let nfft_over_tau = (setup.nfft as f64) / TAU;
    let inv_hop = 1.0 / (hop_len as f64);
    let max_bin_f = setup.freq_bins as f64;
    let max_frame_f = setup.num_frames as f64;

    for m in 0..setup.num_frames {
        let start = m * hop_len;
        frame_g.fill(0.0);
        frame_tg.fill(0.0);

        for (i, ((dst_g, dst_tg), (&gw, &tgw))) in frame_g
            .iter_mut()
            .zip(frame_tg.iter_mut())
            .zip(g_win.iter().zip(tg_win.iter()))
            .enumerate()
        {
            let p_idx = start + i;
            let sample = if p_idx >= setup.pad && (p_idx - setup.pad) < signal.len() {
                signal[p_idx - setup.pad].to_f64()
            } else {
                0.0
            };

            *dst_g = sample * gw;
            *dst_tg = sample * tgw;
        }

        rfft.forward_with_stack(&frame_g, &mut spec_g, MemStack::new(&mut mem))?;
        rfft.forward_with_stack(&frame_tg, &mut spec_tg, MemStack::new(&mut mem))?;

        for k in 0..setup.freq_bins {
            let sg = spec_g[k];
            let mag_sq = sg.re * sg.re + sg.im * sg.im;

            if mag_sq <= 0.0 || Elementary::sqrt(mag_sq) <= setup.thresh {
                continue;
            }

            let stg = spec_tg[k];

            // For a Gaussian window, `g'(tau) = -(1 / sigma^2) * tau * g(tau)`,
            // so `Im(S_{g'} / S_g) = -(1 / sigma^2) * Im(S_{t g} / S_g)`.
            let re_tg_ratio = (stg.re * sg.re + stg.im * sg.im) / mag_sq;
            let im_tg_ratio = (stg.im * sg.re - stg.re * sg.im) / mag_sq;
            let im_dg_ratio = -inv_sigma_sq * im_tg_ratio;

            let k_hat_f = (k as f64) - nfft_over_tau * im_dg_ratio;
            let m_hat_f = (m as f64) + re_tg_ratio * inv_hop;

            if k_hat_f.is_finite() && m_hat_f.is_finite() {
                let k_hat_r = Float::round(k_hat_f);
                let m_hat_r = Float::round(m_hat_f);

                if k_hat_r >= 0.0 && k_hat_r < max_bin_f && m_hat_r >= 0.0 && m_hat_r < max_frame_f
                {
                    power64[(m_hat_r as usize) * setup.freq_bins + (k_hat_r as usize)] += mag_sq;
                }
            }
        }
    }

    let df = setup.fs / (setup.nfft as f64);
    let freqs: Vec<F> = (0..setup.freq_bins)
        .map(|k| F::from_f64((k as f64) * df))
        .collect();

    let times: Vec<F> = (0..setup.num_frames)
        .map(|m| {
            let center_sample = ((m * hop_len) as f64) + setup.tau_center - (setup.pad as f64);
            F::from_f64(center_sample / setup.fs)
        })
        .collect();

    let power: Vec<F> = power64.into_iter().map(F::from_f64).collect();

    Ok(ReassignedReport {
        freqs,
        times,
        power,
        num_frames: setup.num_frames,
        freq_bins: setup.freq_bins,
    })
}
