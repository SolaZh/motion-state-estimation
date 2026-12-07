"""Generate readable report-only vector figures from the frozen results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures' / 'formal'
COLORS = {'quadratic':'#c44e52', 'l1':'#4c72b0', 'huber':'#55a868'}

def main(results_directory=ROOT/'results/formal', output_directory=OUT):
    output_directory.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(results_directory/'aggregate_metrics.csv')
    conditions = ['isolated_mixed_r0.10_m5','contiguous_mixed_r0.10_m5',
                  'isolated_same_r0.10_m5','contiguous_same_r0.10_m5']
    fig, axes = plt.subplots(1,2,figsize=(8,2.8))
    for ax, metric, ylabel in zip(axes, ['velocity_rmse_m_s','relative_displacement_rmse_m'],
                                  ['Velocity RMSE (m/s)','Displacement RMSE (m)']):
        for j,loss in enumerate(COLORS):
            group = data[(data.metric==metric)&(data.loss==loss)].set_index('condition_id').loc[conditions]
            mean=group['mean'].to_numpy()
            err=np.vstack([mean-group.bootstrap_mean_ci_lower,group.bootstrap_mean_ci_upper-mean])
            ax.bar(np.arange(4)+(j-1)*.24,mean,width=.24,color=COLORS[loss],
                   yerr=err,error_kw={'elinewidth':.8,'capsize':2},label={'quadratic':'Quadratic','l1':r'$L_1$','huber':'Huber'}[loss])
        ax.set_xticks(range(4),['Isol.\nmixed','Contig.\nmixed','Isol.\nsame','Contig.\nsame'])
        ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.2)
    axes[0].set_title('(a) Velocity RMSE', fontsize=10)
    axes[1].set_title('(b) Displacement RMSE', fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3)
    fig.tight_layout(rect=(0,0,1,.89))
    fig.savefig(output_directory/'report_factorial.pdf'); plt.close(fig)
    e=np.linspace(-4,4,500)
    fig,ax=plt.subplots(figsize=(5.5,3.4))
    ax.plot(e,.5*e**2,color=COLORS['quadratic'],label='Quadratic')
    ax.plot(e,abs(e),color=COLORS['l1'],linestyle='--',label=r'$L_1$')
    ax.plot(e,np.where(abs(e)<=1.5,.5*e**2,1.5*abs(e)-1.125),color=COLORS['huber'],linestyle='-.',label=r'Huber ($\kappa=1.5$)')
    ax.set(xlabel='Normalized residual $e$',ylabel=r'Loss $\rho(e)$',xlim=(-4,4),ylim=(0,8))
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(output_directory/'report_losses.pdf'); plt.close(fig)

if __name__ == '__main__':
    main()
