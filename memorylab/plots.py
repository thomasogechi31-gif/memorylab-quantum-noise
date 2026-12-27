"""Rebuild the report from the compact tables. No internet or trained object required."""
import textwrap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import numpy as np

INK = '#132d43'
TEAL = '#007c76'
ORANGE = '#c45229'
PALETTE = dict(guided=TEAL, raw='#5279bd', direct=ORANGE, ridge='#8056a5', nominal='#808d96')
GROUPS = ['test','slow','drive','weak','joint']


def render(root):
    figs = root/'figures'
    figs.mkdir(exist_ok=True)
    def table(key):
        return pd.read_csv(root/'results'/f'{key}.csv')
    metrics = table('metrics')
    ml = metrics[metrics.shots==2048].set_index(['split','method'])
    limit, solver = table('limit'),table('solver')
    fits = table('likelihood')
    sampled = fits.groupby(['split','start']).mean(numeric_only=True)
    trace = table('horizons')
    witness = table('revivals').merge(table('design'),on=['uid','split'])
    with PdfPages(root/'MemoryLab_Report.pdf') as pdf, plt.rc_context({
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a7bdc6',
        'text.color':INK,'axes.labelcolor':INK,'font.size':9,'xtick.color':INK,
        'ytick.color':INK,'legend.frameon':False,'lines.linewidth':2}):
        def page(num,label,title,subtitle):
            nonlocal fig,ax
            fig=plt.figure(figsize=(8.5,11))
            fig.text(.085,.932,'MEMORYLAB    /    '+label.upper(),weight='bold',color=TEAL)
            fig.text(.915,.932,f'{num:02d}    /    06',ha='right')
            fig.text(.085,.868,title,size=22,weight='bold')
            fig.text(.085,.822,subtitle,size=11)
            ax=fig.add_axes([.155,.491,.735,.264])
            ax.grid(axis='y',color='#dce7ea',lw=.65)
            ax.set_axisbelow(True)
        def finish(name,notes):
            for y,(heading,body) in zip([.385,.225],notes):
                fig.text(.085,y,heading,weight='bold',color=TEAL,size=13)
                fig.text(.085,y-.024,textwrap.fill(body,88),va='top',size=10.3,linespacing=1.45)
            fig.text(.085,.044,'SIMULATED DATA    /    AI-GENERATED RESEARCH SOFTWARE STUDY',size=8,color=TEAL)
            fig.text(.915,.044,'memorylab.'+name,ha='right',size=8)
            pdf.savefig(fig)
            fig.canvas.draw()
            bounds=ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(figs/(name+'.png'),bbox_inches=bounds.padded(.13),dpi=195)
            plt.close(fig)
        fig=ax=None
        page(1,'Inverse problem','Learning a noisy qubit’s future','Can short, noisy measurements predict the next thirteen process maps?')
        for key in PALETTE:
            d=trace.query("shots==2048 and split=='test' and method==@key")
            ax.plot(d.time,d.error,label=key.capitalize(),c=PALETTE[key])
        ax.legend(ncol=3)
        ax.set(xlabel='Forecast time  •  observations end at 3',ylabel='Mean map error',ylim=(0,None))
        a,b=ml.loc[('test','guided'),'mean'],ml.loc[('test','direct'),'mean']
        finish('forecast',[
            ('Infer the noise before forecasting', 'We simulate a driven qubit with a fluctuating detuning. One network predicts future maps directly. Another estimates the strength and switching rate of the noise, then solves the equations of motion. Both receive the same measured counts and calibrated controls.'),
            ('An advantage with limits',f'Across 544 held-out environments at 2,048 shots per setting, the guided model scores {a:.4f} versus {b:.4f} for direct prediction, a {1-a/b:.1%} reduction. The advantage depends on the training range and on assuming the correct noise mechanism. A numerical fit is more accurate on the comparison sample.')])
        page(2,'Forward model','A check at the damping threshold','The exact coherence crosses from oscillation to smooth decay as switching increases.')
        for ((k,v),g),c in zip(limit.groupby(['k','v']),[TEAL,ORANGE,INK,'#a2559c']):
            ax.plot(g.t,g.analytic,c=c,label=f'k = {k:g}, v = {v:g}')
            ax.scatter(g.t[::40],g.propagated[::40],s=20,edgecolor=c,facecolor='white',zorder=3)
        ax.set(xlabel='Dimensionless time',ylabel='Signed transverse coherence')
        ax.legend()
        finish('limit',[
            ('Lines give the analytic limit. Circles give the propagator.',f'For zero drive and detuning the transverse dynamics reduce to a damped second-order equation. At equal switching and coupling the two roots coincide. The largest absolute discrepancy over the analytic grid is {limit.error.max():.2e}.'),
            ('Independent numerical route',f'The driven problem retains two conditional states. An adaptive ODE solver checks the block exponential on {len(solver)} environments. The largest difference is {solver.ode.max():.2e}. Halving the propagation interval changes the checked maps by at most {solver.refinement.max():.2e}. These checks test numerical agreement within the chosen model.')])
        page(3,'Memory witness','Where distinguishability revives','Each point summarizes one channel history and a search over fixed input pairs.')
        for s,g in witness.groupby('split'):
            ax.scatter(g.amplitude/g.switching,g.expanded,s=13,alpha=.76,label=s)
        ax.set(xscale='log',xlabel='Noise amplitude / switching rate',ylabel='Accumulated positive change')
        ax.legend(ncol=3,fontsize=8)
        avg=witness.groupby('split').expanded.mean()
        finish('witness',[
            ('Tracking a pair of opposite states','For each input direction n, the trace distance of opposite states is the length of M(t)n. Sum its positive increments over time, keeping n fixed. Choose the largest sum across the candidate directions. Repeated increases can give a total above one.'),
            ('A finite search gives a lower bound',f'Among {len(witness)} sampled environments, the mean witness is {avg.slow:.3f} for slow switching and {avg.weak:.4f} for weak coupling. Fine oscillations and untested directions can escape detection. A value near zero cannot establish memoryless dynamics.')])
        page(4,'Generalization','A physical map can still be wrong','The same calibration radius is used across noise and drive regimes at 2,048 shots.')
        x=np.arange(5)
        for i,key in enumerate(['guided','direct','nominal']):
            vals=ml.xs(key,level='method').loc[GROUPS,'mean']
            ax.bar(x+(i-1)*.25,vals,.23,color=PALETTE[key],label=key.capitalize())
        ax.set_xticks(x,['Standard','Slow','Drive','Weak','Joint'])
        ax.set_ylabel('Mean map error')
        ax.legend(ncol=3)
        test,joint=ml.loc[('test','guided')],ml.loc[('joint','guided')]
        finish('shift',[
            ('Check accuracy separately from physicality',f"The direct model violates the Choi positivity tolerance in {ml.loc[('test','direct'),'invalid']:.1%} of standard cases. The guided decoder passes all standard cases. Its mean error nevertheless rises to {joint['mean']:.4f} when slow switching coincides with strong driving."),
            ('Calibration breaks under shift',f'A radius of {test.radius:.4f} covers every forecast time for {test.coverage:.1%} of standard environments and only {joint.coverage:.2%} of joint-shift environments. The radius is an empirical diagnostic. The stratified sampling design gives no general exchangeability guarantee.')])
        page(5,'Likelihood benchmark','When to fit each record','A second estimator uses the measured binomial counts directly, with the same controls.')
        warm=sampled.xs('warm',level='start').loc[GROUPS]
        cold=sampled.xs('cold',level='start').loc[GROUPS]
        for vals,key,c in [(warm.before,'Guided',TEAL),(warm.after,'Guided + fit',ORANGE),(cold.after,'Fixed start + fit',INK)]:
            ax.plot(x,vals,marker='o',color=c,label=key,ls='--' if c==INK else '-')
        ax.set_xticks(x,['Standard','Slow','Drive','Weak','Joint'])
        ax.set(yscale='log',ylabel='Mean map error  •  log scale')
        ax.legend(ncol=3,fontsize=8)
        finish('fit',[
            ('The fitted curves nearly coincide',f'For 64 standard cases, mean error falls from {warm.before.iloc[0]:.5f} to {warm.after.iloc[0]:.5f} after refinement. Average calls fall from {cold.calls.iloc[0]:.1f} with a fixed start to {warm.calls.iloc[0]:.1f} with a learned start. Strong driving reverses this cost advantage. Calls measure objective evaluations, excluding training.'),
            ('Use the optimizer as a reference',f'{int((~fits.success).sum())} of {len(fits)} optimization runs lacked a success flag. All endpoints remain in the averages. The fit assumes known controls and a correctly specified likelihood. A useful next test would inject readout bias and vary the noise model while keeping the estimator fixed.')])
        page(6,'Identifiability','What can early counts resolve?','Sensitivity to the least observable combination of log rates at 2,048 shots.')
        info=table('information').groupby(['split','observations']).smallest.median().unstack()
        for s,c in zip(GROUPS,[TEAL,ORANGE,INK,'#8056a5','#5279bd']):
            ax.plot([4,8,16],info.loc[s],marker='o',label=s,color=c)
        ax.set(yscale='log',xticks=[4,8,16],xlabel='Number of observation times retained',
               ylabel='Median minimum Fisher eigenvalue')
        ax.legend(ncol=3,fontsize=8)
        finish('information',[
            ('Local sensitivity changes by orders of magnitude',f"At 16 times the median smallest eigenvalue is {info.loc['test',16]:.1f} in the standard cohort and {info.loc['weak',16]:.3f} under weak coupling. A small change along the least observable direction then leaves almost the same measurement probabilities."),
            ('A design diagnostic','The calculation differentiates the propagator at the true simulated parameters. Longer prefixes include later times and cost more shots. These curves cannot separate the value of extra data from the value of waiting longer. A fixed-budget design would redistribute the same total number of measurements.')])
