import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import rainflow
from mpl_toolkits.mplot3d import Axes3D
import warnings

#Force Conversion
file_path = r"C:/Users/yatri/Desktop/ablekhanal/Rainflowcounting/tee_joint_first sample/Tee_joint_tailored_first_sample_06_aug.csv"
data = pd.read_csv(file_path, low_memory=False)
# Convert Force to Newtons
data["Force(N)"] = data["Force"] * 9.81
#Drop original Force column
data.drop(columns=['Force'], inplace=True)
#Sort by cycle count ('Count' column)
data_sorted = data.sort_values(by="Count", ascending=True)
#Save to a new CSV
output_path = r"C:/Users/yatri/Desktop/ablekhanal/Rainflowcounting/tee_joint_first sample/Tee_joint_tailored_first_sample_06_aug_FORCE(N).csv"
data_sorted.to_csv(output_path, index=False)


warnings.filterwarnings('ignore', category=UserWarning)
class RainflowConfig:
    # Input/Output settings
    CSV_PATH = output_path
    COLUMN_NAME = "Force(N)"
    NUM_FA_BINS = 20
    NUM_FM_BINS = 20
    MIN_RANGE_FRAC = 0.03
    # Visualization settings
    MAKE_2D_HEATMAP = True
    MAKE_3D_HISTOGRAM = True
    ANNOTATE_HEATMAP = False 
    HEATMAP_CMAP = "coolwarm" 
    USE_LOG_SCALE_3D = False
    
    # Output files
    OUTPUT_FILES = {
        "matrix": "rainflowmatrix.csv",
        "counts": "rainflow_Fa_Fm_counts.csv",
        "counts_sorted": "rainflow_Fa_Fm_counts_sorted.csv",
        "detailed": "rainflow_cycles_detailed.csv",
        "plot_2d": "rainflow_analysis_plot.png",
        "plot_3d": "rainflow_3d_histogram.png",
        "bivariate": "rainflow_bivariate_table.png"
    } 
class RainflowAnalyzer:
    """
    Comprehensive Rainflow Counting Analysis Tool
    
    Features:
    - ASTM E1049 compliant turning point detection
    - Vectorized rainflow matrix computation
    - Multiple visualization options (2D heatmap, 3D histogram, bivariate table)
    - Comprehensive data export capabilities
    - Statistical summary reporting
    """
    def __init__(self, config: RainflowConfig):
        self.config = config
        self.signal = None
        self.turning_points = None
        self.cycles_df = None
        self.rainflow_matrix = None
        self.fa_bins = None
        self.fm_bins = None
        self.fa_centers = None
        self.fm_centers = None
        
    def load_data(self) -> None:
        """Load and preprocess signal data from CSV file"""
        path = Path(self.config.CSV_PATH)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {self.config.CSV_PATH}")
        df = pd.read_csv(path, usecols=[self.config.COLUMN_NAME])
        self.signal = df[self.config.COLUMN_NAME].values.astype(float)
        self.signal = self.signal[np.isfinite(self.signal)]
        
        print(f"Loaded {len(self.signal):,} data points")
        print(f"Signal range: {self.signal.min():.2f} to {self.signal.max():.2f}")
    
    def extract_turning_points(self) -> None:
        """Extract turning points using improved ASTM E1049 methodology"""
        print("Extracting turning points...")
        
        data = self.signal[np.isfinite(self.signal)]
        if len(data) < 3:
            self.turning_points = data
            return
        # Remove consecutive duplicates with tolerance
        filtered = [data[0]]
        for value in data[1:]:
            if abs(value - filtered[-1]) > 1e-10:
                filtered.append(value)
        filtered = np.asarray(filtered, dtype=float)
        if len(filtered) < 3:
            self.turning_points = filtered
            return
        
        # Identify strict extrema (peaks and valleys)
        turning_points = [filtered[0]]
        for i in range(1, len(filtered) - 1):
            prev_val, curr_val, next_val = filtered[i-1:i+2]
            if ((curr_val > prev_val and curr_val > next_val) or  # Peak
                (curr_val < prev_val and curr_val < next_val)):   # Valley
                turning_points.append(curr_val)
        turning_points.append(filtered[-1])
        
        # Remove boundary duplicates
        if len(turning_points) > 1:
            unique_points = [turning_points[0]]
            for point in turning_points[1:]:
                if abs(point - unique_points[-1]) > 1e-10:
                    unique_points.append(point)
            turning_points = unique_points
        
        self.turning_points = np.asarray(turning_points, dtype=float)
        print(f"Found {len(self.turning_points):,} turning points")
    
    def perform_rainflow_counting(self) -> None:
        """Perform rainflow cycle counting and create structured DataFrame"""
        print("Performing rainflow counting...")
        cycles_raw = list(rainflow.extract_cycles(self.turning_points))
        if not cycles_raw:
            raise ValueError(" No cycles found! Check your data and turning point detection.")
        
        # Handle different rainflow output formats
        sample = cycles_raw[0]
        if len(sample) == 5:
            self.cycles_df = pd.DataFrame(cycles_raw, columns=["range", "mean", "count", "i_start", "i_end"])
            self.cycles_df = self.cycles_df[["range", "mean", "count"]].copy()
        elif len(sample) == 3:
            self.cycles_df = pd.DataFrame(cycles_raw, columns=["range", "mean", "count"])
        else:
            self.cycles_df = pd.DataFrame(cycles_raw)
            if self.cycles_df.shape[1] >= 3:
                self.cycles_df = self.cycles_df.iloc[:, :3].copy()
                self.cycles_df.columns = ["range", "mean", "count"]
            else:
                raise ValueError(f"Unexpected cycle format: {self.cycles_df.columns.tolist()}")
        
        print(f"Found {len(self.cycles_df):,} unique cycle types")
        print(f"Total cycles: {self.cycles_df['count'].sum():,}")
    
    def filter_small_cycles(self) -> None:
        """Filter out cycles with very small ranges (optional)"""
        if not self.config.MIN_RANGE_FRAC or self.config.MIN_RANGE_FRAC <= 0:
            return
        
        print("Filtering small cycles...")
        
        signal_range = np.ptp(self.signal)
        min_range = self.config.MIN_RANGE_FRAC * signal_range
        
        before_count = len(self.cycles_df)
        before_total = self.cycles_df["count"].sum()
        
        self.cycles_df = self.cycles_df[self.cycles_df["range"] >= min_range].reset_index(drop=True)
        
        after_count = len(self.cycles_df)
        after_total = self.cycles_df["count"].sum()
        
        print(f"Filtered cycles with range < {min_range:.2f} ({self.config.MIN_RANGE_FRAC*100:.1f}% of signal range)")
        print(f"Cycle types: {before_count:,} → {after_count:,}")
        print(f"Total cycles: {before_total:,} → {after_total:,}")
    
    def compute_stress_parameters(self) -> None:
        """Compute stress amplitude (Fa) and mean stress (Fm)"""
        print("Computing stress parameters...")
        
        self.cycles_df["Fa"] = 0.5 * self.cycles_df["range"]  # Stress amplitude
        self.cycles_df["Fm"] = self.cycles_df["mean"]         # Mean stress
        
        print(f"Fa range: {self.cycles_df['Fa'].min():.2f} to {self.cycles_df['Fa'].max():.2f}")
        print(f"Fm range: {self.cycles_df['Fm'].min():.2f} to {self.cycles_df['Fm'].max():.2f}")
    
    def create_rainflow_matrix(self) -> None:
        """Create 2D rainflow matrix using vectorized operations"""
        print("Building rainflow matrix...")
        
        # Create bin edges with small margins to avoid edge effects
        fa_margin = (self.cycles_df["Fa"].max() - self.cycles_df["Fa"].min()) * 1e-3
        fm_margin = (self.cycles_df["Fm"].max() - self.cycles_df["Fm"].min()) * 1e-3
        
        self.fa_bins = np.linspace(
            self.cycles_df["Fa"].min() - fa_margin,
            self.cycles_df["Fa"].max() + fa_margin,
            self.config.NUM_FA_BINS + 1
        )
        
        self.fm_bins = np.linspace(
            self.cycles_df["Fm"].min() - fm_margin,
            self.cycles_df["Fm"].max() + fm_margin,
            self.config.NUM_FM_BINS + 1
        )
        
        # Compute bin centers
        self.fa_centers = 0.5 * (self.fa_bins[:-1] + self.fa_bins[1:])
        self.fm_centers = 0.5 * (self.fm_bins[:-1] + self.fm_bins[1:])
        
        # Vectorized bin assignment
        fa_idx = np.digitize(self.cycles_df["Fa"].to_numpy(), self.fa_bins) - 1
        fm_idx = np.digitize(self.cycles_df["Fm"].to_numpy(), self.fm_bins) - 1
        fa_idx = np.clip(fa_idx, 0, self.config.NUM_FA_BINS - 1)
        fm_idx = np.clip(fm_idx, 0, self.config.NUM_FM_BINS - 1)
        
        # Build matrix using vectorized operations
        self.rainflow_matrix = np.zeros((self.config.NUM_FM_BINS, self.config.NUM_FA_BINS), dtype=float)
        np.add.at(self.rainflow_matrix, (fm_idx, fa_idx), self.cycles_df["count"].to_numpy().astype(float))
        
        print(f"Matrix dimensions: {self.config.NUM_FM_BINS} × {self.config.NUM_FA_BINS}")
        print(f"Non-zero bins: {np.count_nonzero(self.rainflow_matrix):,}")
        print(f"Total cycles in matrix: {self.rainflow_matrix.sum():,.0f}")
    
    def export_results(self) -> None:
        # 1. Export binned cycle counts (flat format)
        fa_fm_count = []
        nz_indices = np.nonzero(self.rainflow_matrix)
        for i, j in zip(*nz_indices):
            fa_val = self.fa_centers[j]
            fm_val = self.fm_centers[i]
            count = self.rainflow_matrix[i, j]
            fa_fm_count.append({
                "Fa": fa_val,
                "Fm": fm_val,
                "CycleCount": int(count),
                "Min": fm_val - fa_val,
                "Max": fm_val + fa_val,
                "Range": 2 * fa_val
            })
        
        export_df = pd.DataFrame(fa_fm_count).sort_values(["Fm", "Fa"]).reset_index(drop=True)
        export_df.to_csv(self.config.OUTPUT_FILES["counts"], index=False)
        print(f"Saved {self.config.OUTPUT_FILES['counts']} ({len(export_df):,} non-zero bins)")
        export_df.sort_values("CycleCount", ascending=False).to_csv(
            self.config.OUTPUT_FILES["counts_sorted"], index=False
        )
        print(f"Saved {self.config.OUTPUT_FILES['counts_sorted']}")
        cycle_export = self.cycles_df[["range", "mean", "count", "Fa", "Fm"]].copy()
        cycle_export.to_csv(self.config.OUTPUT_FILES["detailed"], index=False)
        print(f"Saved {self.config.OUTPUT_FILES['detailed']}")
        fa_labels = [f"[{self.fa_bins[i]:.3f}, {self.fa_bins[i+1]:.3f})" 
                     for i in range(len(self.fa_bins)-1)]
        fm_labels = [f"[{self.fm_bins[i]:.3f}, {self.fm_bins[i+1]:.3f})" 
                     for i in range(len(self.fm_bins)-1)]
        rainflow_table = pd.DataFrame(
            self.rainflow_matrix.astype(int),
            index=fm_labels,
            columns=fa_labels
        )
        rainflow_table.to_csv(self.config.OUTPUT_FILES["matrix"], index=True)
        print(f"Saved {self.config.OUTPUT_FILES['matrix']}")
    
    def create_2d_visualization(self) -> None:
        if not self.config.MAKE_2D_HEATMAP:
            return
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        matrix_to_plot = np.where(self.rainflow_matrix > 0, self.rainflow_matrix, np.nan)
        im = ax1.imshow(
            matrix_to_plot, aspect="auto", origin="lower",
            extent=[self.fa_bins[0], self.fa_bins[-1], self.fm_bins[0], self.fm_bins[-1]],
            cmap=self.config.HEATMAP_CMAP, interpolation="nearest"
        )
        
        ax1.set_xlabel("Stress Amplitude, Fa", fontsize=12, fontweight='bold')
        ax1.set_ylabel("Mean Stress, Fm", fontsize=12, fontweight='bold')
        ax1.set_title("Rainflow Matrix Heatmap", fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        cbar = plt.colorbar(im, ax=ax1, label="Cycle Count")
        cbar.ax.tick_params(labelsize=10)
        
        # Optional annotations for small matrices
        if self.config.ANNOTATE_HEATMAP and self.rainflow_matrix.size <= 400:
            for i, fm in enumerate(self.fm_centers):
                for j, fa in enumerate(self.fa_centers):
                    val = self.rainflow_matrix[i, j]
                    if val > 0:
                        ax1.text(fa, fm, f"{val:.0f}", ha="center", va="center",
                                fontsize=8, color="white", fontweight='bold')
        
        # Signal preview with turning points
        plot_length = min(5000, len(self.signal))
        t = np.arange(plot_length)
        ax2.plot(t, self.signal[:plot_length], 'steelblue', alpha=0.8, linewidth=0.8, 
                label="Original Signal")
        
        # Add turning points if reasonable number for visualization
        if len(self.turning_points) <= 200:
            # Find approximate positions of turning points in the signal preview
            turn_positions, turn_values = [], []
            for turn_val in self.turning_points[:50]:  # Limit for clarity
                distances = np.abs(self.signal[:plot_length] - turn_val)
                min_idx = np.argmin(distances)
                if distances[min_idx] < np.ptp(self.signal) * 0.01:
                    turn_positions.append(min_idx)
                    turn_values.append(self.signal[min_idx])
            
            if turn_positions:
                ax2.plot(turn_positions, turn_values, 'ro', markersize=4, 
                        alpha=0.7, label="Turning Points")
        
        ax2.set_xlabel("Data Point Index", fontsize=12, fontweight='bold')
        ax2.set_ylabel("Force (N)", fontsize=12, fontweight='bold')
        ax2.set_title(f"Signal Preview (First {plot_length:,} points)", 
                     fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(self.config.OUTPUT_FILES["plot_2d"], dpi=300, bbox_inches="tight", 
                   facecolor='white', edgecolor='none')
        print(f"Saved {self.config.OUTPUT_FILES['plot_2d']}")
        plt.show()
    
    def create_3d_visualization(self) -> None:
        if not self.config.MAKE_3D_HISTOGRAM:
            return 
        # Prepare 3D bar data
        da = np.diff(self.fa_bins)
        dm = np.diff(self.fm_bins)
        A, M = np.meshgrid(self.fa_centers, self.fm_centers)
        dA, dM = np.meshgrid(da, dm)
        x = A.ravel()
        y = M.ravel()
        z = np.zeros_like(x)
        dx = dA.ravel()
        dy = dM.ravel()
        dz = self.rainflow_matrix.ravel().astype(float)
        
        # Apply minimum height for log scale if needed
        if self.config.USE_LOG_SCALE_3D:
            dz = np.where(dz > 0, dz, 0.1)
        
        # Create 3D plot
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection="3d")
        
        # Color bars by height for better visual appeal
        colors = plt.cm.viridis(dz / dz.max()) if dz.max() > 0 else 'steelblue'
        bars = ax.bar3d(x - dx/2, y - dy/2, z, dx, dy, dz, 
                       color=colors, alpha=0.8, edgecolor='black', linewidth=0.1)
        ax.set_xlabel("Stress Amplitude, Fa", fontsize=12, fontweight='bold')
        ax.set_ylabel("Mean Stress, Fm", fontsize=12, fontweight='bold')
        ax.set_zlabel("Cycle Count", fontsize=12, fontweight='bold')
        ax.set_title("Rainflow Matrix — 3D Histogram", fontsize=16, fontweight='bold', pad=20)
        if self.config.USE_LOG_SCALE_3D:
            ax.set_zscale("log")
        # Improve viewing angle
        ax.view_init(elev=20, azim=45)
        plt.tight_layout()
        plt.savefig(self.config.OUTPUT_FILES["plot_3d"], dpi=300, bbox_inches="tight",
                   facecolor='white', edgecolor='none')
        print(f"Saved {self.config.OUTPUT_FILES['plot_3d']}")
        plt.show()
        
        #CREATING BIVARIATE FREQUENCY TABLE     
    def create_bivariate_table_plot(self) -> None:
        fig_width = min(20, 0.6 * self.config.NUM_FA_BINS + 6)
        fig_height = min(20, 0.5 * self.config.NUM_FM_BINS + 4)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        im = ax.imshow(self.rainflow_matrix, aspect="auto", origin="upper",
                      interpolation="nearest", cmap="Blues")
        
        ax.set_title("Rainflow Bivariate Frequency Table", fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel("Fa bins", fontsize=12, fontweight='bold')
        ax.set_ylabel("Fm bins", fontsize=12, fontweight='bold')
        
        # Use bin indices for cleaner appearance
        ax.set_xticks(np.arange(self.config.NUM_FA_BINS))
        ax.set_xticklabels(np.arange(1, self.config.NUM_FA_BINS + 1))
        ax.set_yticks(np.arange(self.config.NUM_FM_BINS))
        ax.set_yticklabels(np.arange(1, self.config.NUM_FM_BINS + 1))
        
        cbar = plt.colorbar(im, ax=ax, label="Cycle Count")
        cbar.ax.tick_params(labelsize=10)
        ax.grid(False)
        
        # Add annotations for smaller matrices
        if self.rainflow_matrix.size <= 400:
            for i in range(self.config.NUM_FM_BINS):
                for j in range(self.config.NUM_FA_BINS):
                    value = int(self.rainflow_matrix[i, j])
                    if value > 0:
                        ax.text(j, i, str(value), ha="center", va="center",
                               fontsize=10, fontweight='bold', color='darkred')
        
        plt.tight_layout()
        plt.savefig(self.config.OUTPUT_FILES["bivariate"], dpi=300, bbox_inches="tight",
                   facecolor='white', edgecolor='none')
        print(f"Saved {self.config.OUTPUT_FILES['bivariate']}")
        plt.show()
    
    def print_summary(self) -> None:
        """Print comprehensive analysis summary"""
        print("\n" + "═" * 70)
        print(" RAINFLOW ANALYSIS SUMMARY REPORT")
        print("═" * 70)
        
        # Data overview
        print(f" DATA OVERVIEW:")
        print(f"Original signal length: {len(self.signal):,} points")
        print(f"Signal range: {self.signal.min():.3f} to {self.signal.max():.3f}")
        print(f"Turning points extracted: {len(self.turning_points):,}")
        
        # Cycle statistics
        print(f"\n CYCLE STATISTICS:")
        print(f"Unique cycle types: {len(self.cycles_df):,}")
        print(f"Total cycles (weighted): {self.cycles_df['count'].sum():,}")
        print(f"Average cycles per type: {self.cycles_df['count'].mean():.1f}")
        
        # Stress parameters
        print(f"\n STRESS PARAMETERS:")
        print(f"Stress Amplitude (Fa):")
        print(f"Min: {self.cycles_df['Fa'].min():.3f}")
        print(f"Max: {self.cycles_df['Fa'].max():.3f}")
        print(f"Mean: {self.cycles_df['Fa'].mean():.3f}")
        print(f"Std: {self.cycles_df['Fa'].std():.3f}")
        
        print(f"Mean Stress (Fm):")
        print(f"Min: {self.cycles_df['Fm'].min():.3f}")
        print(f" Max: {self.cycles_df['Fm'].max():.3f}")
        print(f"Mean: {self.cycles_df['Fm'].mean():.3f}")
        print(f"Std: {self.cycles_df['Fm'].std():.3f}")
        
        # Matrix information
        print(f"\n RAINFLOW MATRIX:")
        print(f"Dimensions: {self.config.NUM_FM_BINS} × {self.config.NUM_FA_BINS}")
        print(f"Non-zero bins: {np.count_nonzero(self.rainflow_matrix):,} / {self.rainflow_matrix.size:,}")
        print(f"Fill ratio: {np.count_nonzero(self.rainflow_matrix)/self.rainflow_matrix.size*100:.1f}%")
        print(f"Max cycles in single bin: {int(self.rainflow_matrix.max()):,}")
        
        # Top cycle bins
        print(f"\n TOP CYCLE BINS (by count):")
        flat_indices = np.unravel_index(np.argsort(self.rainflow_matrix.ravel())[-5:], 
                                       self.rainflow_matrix.shape)
        for idx in range(4, -1, -1):
            i, j = flat_indices[0][idx], flat_indices[1][idx]
            count = int(self.rainflow_matrix[i, j])
            if count > 0:
                fa_val = self.fa_centers[j]
                fm_val = self.fm_centers[i]
                print(f"   • Fa={fa_val:.3f}, Fm={fm_val:.3f}: {count:,} cycles")
        
        print("═" * 70)
        print("Analysis completed successfully!")
        print("═" * 70)
    
    def run_complete_analysis(self) -> None:
        """Execute the complete rainflow analysis workflow"""
        print("Starting Comprehensive Rainflow Analysis")
        print("=" * 50)
        
        try:
            # Core analysis steps
            self.load_data()
            self.extract_turning_points()
            self.perform_rainflow_counting()
            self.filter_small_cycles()
            self.compute_stress_parameters()
            self.create_rainflow_matrix()
            
            # Export results
            self.export_results()
            
            # Create visualizations
            self.create_2d_visualization()
            self.create_3d_visualization()
            self.create_bivariate_table_plot()
            
            # Print summary
            self.print_summary()
            
        except Exception as e:
            print(f"\n Error during analysis: {str(e)}")
            raise

# ═══════════════════════════════════════════════════════════════════════════════
#                               MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Create configuration and analyzer
    config = RainflowConfig()
    analyzer = RainflowAnalyzer(config)
    
    # Run complete analysis
    analyzer.run_complete_analysis()
